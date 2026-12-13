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

            def change_selection(**kwargs):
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
        app.movie.edit.invoke()
        root.update()
        assert app.mode == "cues" and fits(app.go, root)
        app.cue_result = None


if __name__ == "__main__":
    check()
