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
        for mode in ("demo", "new", "revise"):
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
            last = app.pick_buttons["destination"] if mode == "demo" else app.confirm
            last.event_generate("<FocusIn>")
            root.update()
            assert fits(last, app.viewport)
            assert fits(app.go, root)
            if mode != "demo":
                first = app.pick_buttons["audio" if mode == "new" else "previous"]
                first.event_generate("<FocusIn>")
                root.update()
                assert fits(first, app.viewport)
    finally:
        root.destroy()


if __name__ == "__main__":
    check()
