"""Windows wheel probe. Run our own transparent Tk window with a short client area."""
import tkinter as tk

from mv_pipeline.start_ui import Window


def check_history(app):
    from pathlib import Path
    from shutil import copytree
    from tempfile import TemporaryDirectory
    from time import monotonic
    from unittest.mock import patch

    from mv_pipeline import start_history
    from mv_pipeline.io import atomic_json, sha256

    root = app.root
    original = tk.Toplevel

    def transparent(*args, **kwargs):
        window = original(*args, **kwargs)
        window.attributes("-alpha", 0.0)
        return window

    def choose(dialog, path, button):
        with patch.object(start_history.filedialog, dialog, return_value=str(path)) as pick:
            button.invoke()
            assert pick.called
        until = monotonic() + 25
        while history.stop is not None:
            root.update()
            assert monotonic() < until
            root.after(10)
        root.update()
        assert not warning.called, warning.call_args

    with TemporaryDirectory() as tmp, patch.object(tk, "Toplevel", side_effect=transparent), \
            patch.object(start_history.messagebox, "showwarning") as warning:
        folder = Path(tmp) / "試写"
        (folder / "lyrics").mkdir(parents=True)
        (folder / "preview.mp4").write_bytes(b"fixture")
        (folder / "review.html").write_text("local", encoding="utf-8")
        for name in ("timeline.json", "timings.json", "props.json", "lyrics/project.json", "lyrics/analysis.json"):
            atomic_json(folder / name, {})
        atomic_json(folder / "result.json", {"technical_pass": True, "review": "unreviewed",
                                             "sha256": sha256(folder / "preview.mp4")})
        assert fits(app.history_button, root)
        app.history_button.invoke()
        root.update()
        history = app.history
        assert fits(history.action, history.window)
        choose("askdirectory", folder, history.add)
        other = Path(tmp) / "別の版"
        copytree(folder, other)
        choose("askdirectory", other, history.add)
        archive = Path(tmp) / "まとめ.orpheus"
        choose("asksaveasfilename", archive, history.action)
        assert history.summary["verified"] and archive.is_file()
        choose("askopenfilename", archive, history.pick)
        history.cancel_run()  # queued after the worker has finished
        assert history.stop is None
        for select_another in (False, True):
            history.refresh(0)

            def change_selection(select_another=select_another, **kwargs):
                history.items.selection_clear(0, "end")
                if select_another:
                    history.items.selection_set(1)
                return tmp

            with patch.object(start_history.filedialog, "askdirectory", side_effect=change_selection), \
                    patch.object(history, "start") as start:
                history.action.invoke()
                assert not start.called and "選択が変わりました" in history.status["text"]
        history.refresh(0)
        choose("askdirectory", tmp, history.action)
        assert fits(history.use, history.window) and fits(history.action, history.window)
        restored = history.restored
        assert restored != folder and (restored / "preview.mp4").read_bytes() == b"fixture"
        history.use.invoke()
        root.update()
        args = app.request()
        assert args.mode == "revise" and not args.reviewed and not args.lyrics and args.previous == str(restored)
        assert app.current_result()["review_page"] == str(restored / "review.html")


def fits(widget, area):
    top, left = widget.winfo_rooty() - area.winfo_rooty(), widget.winfo_rootx() - area.winfo_rootx()
    return (widget.winfo_ismapped()
            and 0 <= top <= area.winfo_height() - widget.winfo_height()
            and 0 <= left <= area.winfo_width() - widget.winfo_width())


def check():
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-alpha", 0.0)
        # Constrain this window only. Do not change the host's screen settings.
        root.winfo_screenheight = lambda: 560
        errors = []
        root.report_callback_exception = lambda kind, value, tb: errors.append((kind, value))
        app = Window(root)
        app.cancel_run()
        assert app.stop is None
        root.deiconify()
        root.update()
        assert root.winfo_height() <= 448
        target = "C:/Orpheus/" + "長い名前/" * 15 + "音楽 と 歌詞"
        app.set_path("destination", target)
        for mode in ("demo", "new", "revise", "cues"):
            app.buttons[mode].invoke()
            root.update()
            assert fits(app.go, root) and fits(app.buttons[mode], root)
            assert app.viewport.canvasy(0) == 0
            entry = app.entries["destination"][0]
            assert entry.get() == target and entry.xview()[1] >= 0.99
            entry.event_generate("<<SelectAll>>")
            root.update()
            assert entry.selection_present() and entry.index("sel.last") == len(target)
            assert app.scrollbar.winfo_manager()
            app.viewport.event_generate("<MouseWheel>", delta=-120)
            root.update()
            assert app.viewport.canvasy(0) > 0
            app.viewport.yview_moveto(0)
            root.update()
            last = app.pick_buttons["destination"] if mode in ("demo", "cues") else app.confirm
            last.event_generate("<FocusIn>")
            root.update()
            assert fits(last, app.viewport)
            assert fits(app.go, root)
            if mode != "demo":
                first = app.pick_buttons[{"new": "audio", "revise": "previous", "cues": "cue_sheet"}[mode]]
                first.event_generate("<FocusIn>")
                root.update()
                assert fits(first, app.viewport)
        check_movie(app)
        app.set_path("cue_sheet", "初めての台本.json")
        app.set_path("cue_audio", "試聴.wav")
        app.cue_fps.set("23.976")
        app.cue_result = {"editor": "edit.html"}
        app.show_result()
        root.update()
        assert app.request().fps == "23.976" and app.request().audio == "試聴.wav"
        assert fits(app.open_review, root) and not app.revise.winfo_ismapped()
        assert not app.settings.winfo_ismapped() and not app.confirm.winfo_ismapped()
        app.progress(5)
        app.select("new")
        root.update()
        assert float(app.gauge.place_info()["relwidth"]) == 0
        assert not app.request().audio and not app.request().lyrics
        assert app.settings.winfo_ismapped() and not app.open_review.winfo_ismapped()
        app.select("cues")
        root.update()
        assert app.request().lyrics == "初めての台本.json" and app.cue_rate.get() == "23.976"
        assert app.open_review.winfo_ismapped()
        check_history(app)
        check_failure_and_stop(app)
        check_bench(app)
        assert not errors, errors
    finally:
        root.destroy()


def check_movie(app):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    from PIL import Image

    from mv_pipeline import start_movie

    root = app.root
    top = tk.Toplevel

    def transparent(*args, **kwargs):
        win = top(*args, **kwargs)
        win.attributes("-alpha", 0.0)
        return win

    with TemporaryDirectory() as tmp, patch.object(tk, "Toplevel", side_effect=transparent):
        base = Path(tmp) / "test.png"
        Image.new("RGB", (320, 180)).save(base)
        app.cue_result = {"project": tmp, "audio_copied": True, "fps": 24, "mora": 3, "glyphs": 2}
        app.show_result()
        root.update()
        assert fits(app.to_movie, root)
        sheet = str(Path(tmp) / "cues.edited.json")
        with patch.object(start_movie.filedialog, "askopenfilename", return_value=sheet):
            app.to_movie.invoke()
        root.update()
        assert app.request().mode == "movie" and app.request().lyrics == sheet
        assert app.request().audio == str(Path(tmp) / "audio.wav")
        assert not app.confirm.winfo_ismapped() and not app.open_review.winfo_ismapped()
        assert fits(app.go, root)
        app.movie.mute.invoke()
        assert not app.request().audio and app.request().silent
        app.set_path("movie_base", str(base))
        app.movie.pick.event_generate("<FocusIn>")
        root.update()
        assert fits(app.movie.pick, app.viewport)
        app.movie.pick.invoke()
        root.update()
        picker = app.movie.picker
        assert fits(picker.apply, picker.window)
        w, h = picker.view
        picker.canvas.event_generate("<Button-1>", x=w // 2, y=h // 2)
        picker.scale.set(35)
        root.update()
        picker.apply.invoke()
        assert app.request().mouth == ("160", "90", "35")
        app.movie.clear.invoke()
        assert app.request().mouth == ("", "", "")
        check_photo_and_video(app, Path(tmp))
        app.movie.edit.invoke()
        root.update()
        assert app.mode == "cues" and fits(app.go, root)
        app.cue_result = None


def check_photo_and_video(app, folder):
    """横向きの記録・奇数の寸法の写真と、動画の背景でも位置を決められる。"""
    from unittest.mock import patch

    import numpy as np
    from PIL import Image

    from mv_pipeline import encode, start_movie
    from mv_pipeline.io import atomic_json

    root = app.root
    photo = folder / "写真.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (301, 201), "#304050").save(photo, exif=exif)
    app.set_path("movie_base", str(photo))
    app.movie.pick.invoke()
    root.update()
    assert app.movie.picker.size == (200, 300) and fits(app.movie.picker.apply, app.movie.picker.window)
    app.movie.picker.apply.invoke()
    assert app.request().mouth[:2] == ("100", "150") and "--prepare-base" in app.request().arguments(folder / "new")
    app.movie.clear.invoke()

    clip = folder / "背景.mp4"
    encode.write_video(clip, (np.full((90, 160, 3), 20 + 18 * i, np.uint8) for i in range(12)), (160, 90), 12, 12, 12)
    sheet = folder / "voice.json"
    atomic_json(sheet, [{"mora": [["a", .5, .9]]}])
    app.set_path("movie_sheet", str(sheet))
    app.set_path("movie_base", str(clip))
    app.movie.pick.invoke()
    root.update()
    picker = app.movie.picker
    assert picker.size == (160, 90) and picker.frame.get() == 6 and fits(picker.apply, picker.window)
    before = picker.photo
    picker.seek.set(11)
    picker.load_frame()
    root.update()
    assert picker.photo is not before and "11" in picker.times["text"]
    picker.canvas.focus_force()
    picker.canvas.event_generate("<Right>")
    root.update()
    assert picker.x in (80, 81)
    picker.window.destroy()

    broken = folder / "壊れた.mp4"
    broken.write_bytes(b"not a movie")
    app.set_path("movie_base", str(broken))
    with patch.object(start_movie.messagebox, "showinfo") as notice:
        app.movie.pick.invoke()
        assert notice.called
    app.set_path("movie_base", "")


def wait(app, seconds=60):
    from time import monotonic
    until = monotonic() + seconds
    while app.stop is not None:
        app.root.update()
        assert monotonic() < until, "処理が終わりません"
        app.root.after(10)
    app.root.update()


def check_failure_and_stop(app):
    """失敗は直す所つきで残り、中止は FFmpeg の終わりを待たない。"""
    import wave
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from time import monotonic
    from unittest.mock import patch

    from PIL import Image

    from mv_pipeline import process, start_ui
    from mv_pipeline.io import atomic_json

    root = app.root
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        app.set_path("destination", str(folder))
        app.select("cues")
        app.set_path("cue_sheet", str(folder / "ありません.json"))
        app.go.invoke()
        wait(app)
        dialog = app.error
        dialog.window.attributes("-alpha", 0.0)
        root.update()
        assert "分類  FILE_NOT_FOUND" in dialog.text and "次にすること" in dialog.text and "ありません.json" in dialog.text
        # 端末のクリップボードは書き換えない
        with patch.object(dialog.window, "clipboard_clear"), patch.object(dialog.window, "clipboard_append") as copied:
            dialog.copy.invoke()
        copied.assert_called_once_with(dialog.text)
        dialog.close.invoke()

        base, sheet, sound = folder / "base.png", folder / "cues.json", folder / "long.wav"
        Image.new("RGB", (1280, 720)).save(base)
        atomic_json(sheet, [{"text": "A", "glyphs": [0], "stop": 600}])
        with wave.open(str(sound), "wb") as clip:
            clip.setparams((1, 2, 8000, 0, "NONE", ""))
            clip.writeframes(bytes(2 * 8000 * 600))
        app.select("movie")
        app.set_path("movie_sheet", str(sheet))
        app.set_path("movie_base", str(base))
        app.set_path("movie_audio", str(sound))
        known = {path.name for path in folder.iterdir()}
        app.go.invoke()
        until = monotonic() + 60
        while not any(p.poll() is None for p in list(process._running)) or not any(
                part.stat().st_size for part in folder.glob("**/*.part.mp4")):
            root.update()
            assert monotonic() < until, "書き出しが始まりません"
        with patch.object(start_ui.messagebox, "showinfo") as notice:
            began = monotonic()
            app.cancel.invoke()
            wait(app, 20)
            assert notice.called and "中止" in notice.call_args.args[1]
        assert monotonic() - began < 8
        assert {path.name for path in folder.iterdir()} == known, "作りかけのファイルが残っています"
        assert not any(p.poll() is None for p in list(process._running))


def check_bench(app):
    """画面から開いたワークベンチは、保存先のフォルダーだけを使い、窓を閉じると終わる。"""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from time import monotonic
    from unittest.mock import patch

    from mv_pipeline import start_bench, start_ui

    with TemporaryDirectory() as tmp, patch.object(start_bench.webbrowser, "open") as browser:
        app.set_path("destination", str(Path(tmp) / "作品"))
        assert fits(app.bench_button, app.root)
        app.bench_button.invoke()
        until = monotonic() + 20
        while "ワークベンチを" not in app.status["text"]:
            app.root.update()
            assert monotonic() < until
            app.root.after(10)
        server = app.bench.server
        assert browser.call_args.args[0] == server.url and server.bench.folders.roots == [(Path(tmp) / "作品").resolve()]
        app.bench_button.invoke()
        assert browser.call_count == 2 and app.bench.server is server
        with patch.object(start_ui.messagebox, "askokcancel", return_value=False) as asked:
            app.close()
            assert asked.called and app.bench.running
        app.bench.close()
        until = monotonic() + 5
        while "終了しました" not in app.status["text"]:
            app.root.update()
            assert monotonic() < until
        assert not app.bench.running


def check_english():
    import os
    import re
    from unittest.mock import patch

    with patch.dict(os.environ, ORPHEUS_LANG="en"):
        root = tk.Tk()
        try:
            root.attributes("-alpha", 0.0)
            app = Window(root)
            for mode in ("demo", "new", "revise", "cues", "movie"):
                app.select(mode)
                root.update()
                stack: list[tk.Misc] = [root]
                left = []
                while stack:
                    item = stack.pop()
                    stack.extend(item.winfo_children())
                    if "text" in item.keys() and re.search("[ぁ-んァ-ヶ一-龥]", str(item["text"])):
                        left.append(item["text"])
                assert not left, left
                assert fits(app.go, root) and fits(app.history_button, root)
        finally:
            root.destroy()


if __name__ == "__main__":
    check()
    check_english()
