"""Windows wheel probe. Run our own transparent Tk window with a short client area."""
import tkinter as tk

from mv_pipeline.start_ui import Window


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
        app = Window(root)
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
    finally:
        root.destroy()


if __name__ == "__main__":
    check()
