"""Build a Windows trial from synthetic examples and a clean, tracked source snapshot."""

import io
import re
import subprocess
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from mv_pipeline import __version__
from mv_pipeline.validate import require

from . import archive, browser, samples

WHEEL = f"orpheus_mv_pipeline-{__version__}-py3-none-any.whl"
DIST = f"orpheus_mv_pipeline-{__version__}.dist-info/"
ALLOWED = browser.ALLOWED | {
    "Start-Orpheus.cmd",
    "Start-Orpheus.sh",
    "Start-Orpheus.command",
    "Windows-Help.html",
    "prepare.py",
    "requirements.txt",
    "uv.toml",
    WHEEL,
    browser.MOTION + "face.png",
    browser.MOTION + "timing.json",
}
SOURCE = (
    "pyproject.toml",
    "uv.lock",
    "LICENSE",
    "README.md",
    "src",
    "docs",
    "contracts",
    "prompts",
    "tools/model3d/pyproject.toml",
)
PAGES = {
    "mv_pipeline/ui/song_review.html",
    "mv_pipeline/ui/song_review.mjs",
    "mv_pipeline/ui/cue_editor.html",
    "mv_pipeline/ui/cue_editor.mjs",
    "mv_pipeline/ui/page_keep.mjs",
    "mv_pipeline/ui/page_timeline.mjs",
    "mv_pipeline/ui/workbench.html",
    "mv_pipeline/ui/workbench.mjs",
    "mv_pipeline/story/review.html",
    "mv_pipeline/story/kanji.html",
    "mv_pipeline/story/page.mjs",
}
RESOURCES = "orpheus_catalog/_resources/"
LAUNCHERS = ("Start-Orpheus.cmd", "Start-Orpheus.sh", "Start-Orpheus.command")
WHEELS_LIMIT = 1024**3


def _source(entry):
    """Return the one source path permitted for this entry, or None for build metadata."""
    require(
        not set(entry.split("/")) & {"", ".", ".."} and not any(c in entry for c in "\\:\0"),
        "wheel のパスが不正です",
    )
    if entry.startswith(DIST):
        rest = entry.removeprefix(DIST)
        if rest == "licenses/LICENSE":
            return "LICENSE"
        require(rest in {"METADATA", "WHEEL", "RECORD", "entry_points.txt"}, f"不明なメタデータ: {entry}")
        return None
    if entry.startswith(RESOURCES):
        value = entry.removeprefix(RESOURCES)
        require(
            (value.startswith(("docs/", "prompts/")) and value.endswith(".md"))
            or (value.startswith("contracts/") and value.endswith(".schema.json")),
            f"不明な資料: {entry}",
        )
        return value
    require(
        entry in PAGES
        or (entry.startswith(("mv_pipeline/", "orpheus_catalog/")) and entry.endswith((".py", ".json"))),
        f"不明な配布ファイル: {entry}",
    )
    return "src/" + entry


def inspect_wheel(data, source=None):
    with ZipFile(io.BytesIO(data)) as wheel:
        names = wheel.namelist()
        require(all(info.orig_filename == info.filename for info in wheel.infolist()), "wheel の名前が不正です")
        require(len(names) == len({n.casefold() for n in names}), "wheel に重複があります")
        require(sum(i.file_size for i in wheel.infolist()) <= 128 * 1024**2, "wheel が大きすぎます")
        required = PAGES | {
            "mv_pipeline/start.py",
            "mv_pipeline/start_ui.py",
            DIST + "licenses/LICENSE",
            DIST + "RECORD",
            DIST + "METADATA",
        }
        require(required.issubset(names), "制作画面や必要なファイルが足りません")
        for entry in names:
            path = _source(entry)
            contents = wheel.read(entry)
            if source is not None and path is not None:
                require(contents == (source / path).read_bytes(), f"配布元と違うファイル: {entry}")


def _run(work, *args):
    return subprocess.run(args, cwd=work, check=True, stdout=subprocess.PIPE).stdout


def _requirements(deps, wheel):
    rows = deps.decode("utf-8").replace("\\\r\n", " ").replace("\\\n", " ").splitlines()
    require(bool(rows), "依存関係が空です")
    for row in rows:
        require(
            re.fullmatch(
                r"[A-Za-z0-9_.-]+==[A-Za-z0-9.!+_-]+(?: ; [^\\\r\n#]+?)?(?:\s+--hash=sha256:[a-f0-9]{64})+", row
            ),
            "版と SHA-256 を固定できない依存関係があります",
        )
    return deps.replace(b"\r\n", b"\n").rstrip() + f"\n./{WHEEL} --hash=sha256:{archive.digest(wheel)}\n".encode()


def _wheel(home):
    clean = home / "clean"
    # Never build from the potentially private contents of the user's source directory.
    _run(samples.REPO, "git", "diff", "--quiet", "HEAD", "--", *SOURCE)
    snapshot = _run(samples.REPO, "git", "archive", "--format=zip", "HEAD", "--", *SOURCE)
    with ZipFile(io.BytesIO(snapshot)) as tracked:
        tracked.extractall(clean)
    with (clean / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)
    required_uv = project["tool"]["uv"]["required-version"]
    _run(clean, "uv", "build", "--wheel", "--out-dir", "dist")
    data = (clean / "dist" / WHEEL).read_bytes()
    inspect_wheel(data, clean)
    deps = _run(
        clean,
        "uv",
        "export",
        "--locked",
        "--no-dev",
        "--extra",
        "fx",
        "--no-emit-project",
        "--format",
        "requirements.txt",
        "--no-header",
        "--no-annotate",
    )
    return {
        WHEEL: data,
        "uv.toml": f'required-version = "{required_uv}"\n'.encode(),
        "requirements.txt": _requirements(deps, data),
    }


def _script(files):
    template = (samples.HERE / "prepare.py").read_text(encoding="utf-8")
    for key, value in (
        ("__REQUIREMENTS__", archive.digest(files["requirements.txt"])),
        ("__WHEEL__", WHEEL),
        ("__DIGEST__", archive.digest(files[WHEEL])),
    ):
        template = browser._replace(template, key, value)
    return template.encode()


def _launchers():
    """ソース版と同じ起動用スクリプト。cmd は CRLF、sh は LF で入れる。"""
    result = {}
    for name in LAUNCHERS:
        text = (samples.REPO / name).read_text(encoding="ascii")
        result[name] = text.replace("\n", "\r\n" if name.endswith(".cmd") else "\n").encode()
    return result


def _wheels(folder, requirements):
    """初回を通信なしにする wheel。固定した SHA-256 の一覧にあるものだけを入れる。取得はしない。"""
    if folder is None:
        return {}
    known = set(re.findall(rb"--hash=sha256:([a-f0-9]{64})", requirements))
    paths = sorted(Path(folder).glob("*.whl"))
    require(bool(paths), "--wheels のフォルダーに .whl がありません")
    result = {}
    for path in paths:
        data = path.read_bytes()
        require(archive.digest(data).encode() in known, f"固定した依存関係の一覧に無い wheel です: {path.name}")
        result[f"wheels/{path.name}"] = data
    return result


def signature(path):
    """配布物の署名の有無。隣の署名ファイルは見つけるだけで、正しさは確かめない。"""
    path = Path(path)
    beside = [path.name + end for end in (".sig", ".asc", ".minisig", ".sigstore.json") if path.with_name(path.name + end).is_file()]
    return {
        "signed": False if not beside else None,
        "files": beside,
        "note": "署名ファイルがあります。この検査では正しさを確かめていません。署名した人の手順で確かめてください。" if beside
        else "署名はありません。SHA-256 の照合は壊れや入れ違いを見つけるだけで、作った人を証明しません。",
    }


def _help():
    text = (samples.REPO / "Windows-Help.html").read_text(encoding="utf-8")
    left, right = text.index("<h2>"), text.index("<h2><code>ORP-03")
    text = (
        text[:left]
        + """
<h2><code>ORP-01</code>起動に使うソフトを選びます</h2>
<p>次のどちらかを用意してください。<code>wheels</code> フォルダーがあれば、必要なライブラリは通信せずにそこから入れます。なければ初回にインターネットから取得し、展開先の <code>.venv-orpheus</code> に準備します。処理には書き込みできる場所と空き容量が必要です。</p>
<ul>
<li><a href="https://docs.astral.sh/uv/getting-started/installation/">uv 0.13.5 以上</a> を PATH に設定します。Python がなければ uv が取得します。</li>
<li>または <a href="https://www.python.org/downloads/windows/">Python 3.11〜3.13</a>（64 ビット、Tk・venv・pip 付き）を PATH に設定します。uv がなければこの方法が選ばれます。</li>
</ul>
<p>特定の Python を使う場合は、展開先で PowerShell を開き、最初に次の 2 行を実行します。引用符の中は実際の Python の場所に直してください。</p>
<p><code>$env:ORPHEUS_PYTHON = 'C:\\Python313\\python.exe'</code><br><code>.\\Start-Orpheus.cmd</code></p>
<h2><code>ORP-02</code>制作環境を準備できませんでした</h2>
<p>表示されたファイル名、接続、書き込み権限、Python と uv の版を確かめます。通常は起動し直せます。ファイルの不足や変更、別の環境との重複が表示された場合は、ZIP 全体を新しい場所に展開してください。作品のフォルダーを上書きしないでください。</p>
<p>フォルダーを移したり、使用した Python を削除したりしたあとは、次の起動で環境を直します。直すために通信が必要になることがあります。<a href="はじめに.html#create">見本で試す手順に戻る</a></p>
"""
        + text[right:]
    )
    return browser._replace(text, "このソース版", "この試用版").encode()


def _home(data):
    page = data.decode().replace("ブラウザー体験版", "Windows 制作体験版")
    page = browser._replace(
        page,
        "保存できるのは編集した時刻のファイルです。",
        '保存した台本から <a href="#create">Windows で動画を作る →</a>',
    )
    page = browser._replace(
        page,
        "この体験版はオフラインで動き、外部への通信やアカウント登録はありません。自分の曲の読み込みや MP4 の書き出しは制作版の機能です。",
        "ブラウザーでの編集はオフラインで使えます。Windows の制作画面は初回の準備に通信が必要です。",
    )
    intro = (samples.HERE / "windows.html").read_text(encoding="utf-8")
    page = browser._replace(page, "</main>", intro + "\n</main>")
    check = browser.Links("はじめに.html", ALLOWED | {archive.INDEX})
    check.feed(page)
    check.close()
    return page.encode()


def _validate(files):
    inspect_wheel(files[WHEEL])
    require(
        all(files[name] == data for name, data in _launchers().items()) and _script(files) == files["prepare.py"],
        "起動用のファイルが一致しません",
    )
    deps = files["requirements.txt"].rstrip().rpartition(b"\n")[0]
    require(_requirements(deps, files[WHEEL]) == files["requirements.txt"], "wheel の指定が一致しません")
    with (samples.REPO / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["tool"]["uv"]["required-version"]
    require(files["uv.toml"] == f'required-version = "{version}"\n'.encode(), "uv の指定が一致しません")


def verify(path):
    path = Path(path)
    with ZipFile(path) as z:
        wheels = {name.removeprefix(archive.ROOT) for name in z.namelist() if name.startswith(archive.ROOT + "wheels/")}
        require(all(re.fullmatch(r"wheels/[A-Za-z0-9_.+-]+\.whl", name) for name in wheels), "wheels に別のファイルがあります")
    report = archive.verify(path, ALLOWED | wheels, limit=WHEELS_LIMIT if wheels else archive.LIMIT)
    with ZipFile(path) as z:
        known = z.read(archive.ROOT + "requirements.txt")
        for name in wheels:
            require(archive.digest(z.read(archive.ROOT + name)).encode() in known, f"固定した依存関係の一覧に無い wheel です: {name}")
        _validate(
            {
                name: z.read(archive.ROOT + name)
                for name in (WHEEL, "requirements.txt", "prepare.py", *LAUNCHERS, "uv.toml")
            }
        )
    return {**report, "bundled_wheels": len(wheels), "signature": signature(path)}


def runtime_files(work):
    files = _wheel(work)
    files.update(_launchers())
    files["prepare.py"] = _script(files)
    files["Windows-Help.html"] = _help()
    _validate(files)
    return files


def build(out, font=None, wheels=None):
    out = Path(out)
    require(
        out.suffix.lower() == ".zip" and not out.exists() and not out.is_symlink(),
        "新しい ZIP の名前を指定してください",
    )
    with TemporaryDirectory(prefix="orpheus-windows-") as temp:
        work = Path(temp)
        files = runtime_files(work)
        bundled = _wheels(wheels, files["requirements.txt"])
        files.update(browser.browser_files(work, font=font))
        files["はじめに.html"] = _home(files["はじめに.html"])
        for src, dest in (("face.png", "face.png"), ("original/timing.json", "timing.json")):
            files[browser.MOTION + dest] = (work / src).read_bytes()
        files.update(bundled)
    archive.publish(out, files, ALLOWED | set(bundled), limit=WHEELS_LIMIT if bundled else archive.LIMIT)
    return {**verify(out), "archive": str(out.absolute())}
