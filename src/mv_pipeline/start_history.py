"""Pick local song projects, save revisions, or restore one revision for another edit."""

import queue
import secrets
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from . import process, song_history
from .i18n import message
from .io import PipelineError
from .start_ui import BG, FIELD, GOLD, INK, MINT, MUTED, PANEL
from .start_words import Button, filedialog, messagebox


def _size(n):
    return f"{n / 1_000_000:,.1f} MB" if n >= 100_000 else f"{n:,} B"


def _stamp(archive):
    info = archive.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _verified(path, progress):
    stamp = _stamp(path)
    summary = song_history.inspect(path, verify=True, progress=progress)
    if stamp != _stamp(path):
        raise PipelineError("検査中に履歴が変わりました。もう一度開いてください。")
    return summary, stamp


class HistoryDialog:
    def __init__(self, app):
        self.app = app
        self.sources = []
        self.summary = None
        self.restored = None
        self.stop = None
        self.queue = queue.SimpleQueue()
        self.mode = "pack"
        self.window = win = tk.Toplevel(app.root, bg=BG, padx=18, pady=14)
        win.title(message("試写の保管と復元  ·  Orpheus"))
        win.transient(app.root)
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<Escape>", lambda event: self.close())
        self.controls = []

        tabs = tk.Frame(win, bg=BG)
        tabs.pack(fill="x")

        def button(parent, text, callback, primary=False):
            widget = Button(parent, text=text, command=callback, cursor="hand2", font=(app.face, 10, "bold"),
                               bd=0, padx=13, pady=7, relief="flat", activebackground=MINT, activeforeground=BG,
                               fg=BG if primary else INK, bg=GOLD if primary else "#283340")
            self.controls.append(widget)
            return widget

        self.saving = button(tabs, "新しく保管", lambda: self.select("pack"))
        self.saving.pack(side="left", padx=(0, 6))
        self.opening = button(tabs, "履歴から復元", lambda: self.select("restore"))
        self.opening.pack(side="left")
        self.hint = app.label(win, "", MUTED)
        self.hint.pack(fill="x", pady=(10, 8))
        bar = tk.Frame(win, bg=BG)
        bar.pack(fill="x", pady=(0, 6))
        self.add = button(bar, "試写を追加", self.choose)
        self.current = button(bar, "今回の結果を追加", self.latest)
        self.remove = button(bar, "一覧から外す", self.discard)
        self.pick = button(bar, "履歴を開いて検査", self.browse)
        self.caption = app.label(bar, "", INK)
        self.caption.configure(width=1)

        foot = tk.Frame(win, bg=BG)
        foot.pack(side="bottom", fill="x", pady=(6, 0))
        self.close_button = button(foot, "閉じる", self.close)
        self.close_button.pack(side="left")
        self.action = button(foot, "保管する", self.perform, primary=True)
        self.use = button(foot, "復元した版を直す", self.edit)
        self.folder = button(foot, "復元先を開く", self.open_folder)
        self.cancel = button(foot, "中止", self.cancel_run)
        self.status = app.label(win, "", MINT)
        self.status.configure(width=1)
        self.status.pack(side="bottom", fill="x", pady=(6, 0))
        self.location = tk.StringVar(win)
        self.field = tk.Entry(win, textvariable=self.location, width=10, state="readonly", relief="flat",
                              fg=MUTED, readonlybackground=FIELD, font=(app.face, 10))
        self.field.pack(side="bottom", fill="x", ipady=5, pady=(6, 0))
        self.field.bind("<Configure>", lambda event: self.field.xview_moveto(1))
        box = tk.Frame(win, bg=PANEL)
        box.pack(fill="both", expand=True)
        vbar = ttk.Scrollbar(box, orient="vertical")
        vbar.pack(side="right", fill="y")
        hbar = ttk.Scrollbar(box, orient="horizontal")
        hbar.pack(side="bottom", fill="x")
        self.items = tk.Listbox(box, width=1, height=5, bg=PANEL, fg=INK, font=(app.face, 10),
                                selectbackground=MINT, selectforeground=BG, exportselection=False,
                                highlightthickness=0, bd=0, yscrollcommand=vbar.set, xscrollcommand=hbar.set)
        self.items.pack(fill="both", expand=True)
        self.items.bind("<<ListboxSelect>>", self.selected)
        vbar.configure(command=self.items.yview)
        hbar.configure(command=self.items.xview)
        self.select("pack")
        win.update_idletasks()
        width = max(660, win.winfo_reqwidth() + 16)
        height = win.winfo_reqheight()
        win.minsize(width, height - self.items.winfo_reqheight() + 56)
        win.geometry(f"{width}x{min(max(435, height), max(360, app.root.winfo_screenheight() - 112))}")
        win.grab_set()

    def select(self, mode):
        if self.stop is not None:
            return
        self.mode = mode
        self.restored = None
        pack = mode == "pack"
        for b in (self.add, self.current, self.remove, self.pick, self.caption):
            b.pack_forget()
        for b, on in ((self.saving, pack), (self.opening, not pack)):
            b.configure(fg=BG if on else INK, bg=MINT if on else "#283340")
        self.hint.configure(text=("追加した試写フォルダー全体を保管します。音源・画像・歌詞・パスも含みます。\n"
                                  "元のファイルは残ります。保管先には別途、空き容量が必要です。" if pack else
                                  "ご自身で作った履歴を開いてください。全ファイルを照合してから一覧を表示します。\n"
                                  "復元先には新しいフォルダーを作ります。既存の試写は上書きしません。"))
        for b in (self.add, self.current, self.remove) if pack else (self.pick,):
            b.pack(side="left", padx=(0, 6))
        self.caption.pack(side="left", fill="x", expand=True)
        self.action.configure(text="保管先を選ぶ" if pack else "選んだ版を復元")
        self.refresh()

    def refresh(self, index=None):
        self.items.delete(0, "end")
        pack = self.mode == "pack"
        rows = self.sources if pack else self.summary["revisions"] if self.summary else []
        for i, row in enumerate(rows, 1):
            self.items.insert("end", f"  {i:02}     {_size(row['bytes'])}     " + message(f"{row['files']:,} 個") + f"     {row['name']}")
        if rows:
            i = len(rows) - 1 if index is None else min(index, len(rows) - 1)
            self.items.selection_set(i)
            self.items.see(i)
        self.caption.configure(text=f"{len(rows)} 版")
        if pack:
            total = sum(row["bytes"] for row in rows)
            text = f"保管前の合計　{_size(total)}" if rows else "「試写を追加」で、result.json が入ったフォルダーを選びます。"
        elif self.summary:
            text = f"照合済み　元の合計 {_size(self.summary['total_bytes'])}　履歴 {_size(self.summary['archive_bytes'])}"
        else:
            text = "保管した .orpheus ファイルを選び、復元する版を指定します。"
        self.status.configure(text=text, fg=MINT)
        self.changed()

    def selected(self, event):
        if self.restored and self.mode == "restore" and self.items.curselection() != (self.restored_index,):
            self.restored = None
            self.status.configure(text="復元する版を選びました。")
        self.changed()

    def changed(self):
        if self.stop is not None:
            return
        pos = self.items.curselection()
        pack = self.mode == "pack"
        self.current.configure(state="normal" if self.app.result else "disabled")
        self.remove.configure(state="normal" if pos else "disabled")
        self.action.configure(state="normal" if (self.sources if pack else pos) else "disabled")
        self.action.pack(side="right")
        self.use.pack_forget()
        self.folder.pack_forget()
        if pack:
            self.path(self.sources[pos[0]]["project"] if pos else "")
        elif self.restored:
            self.use.pack(side="right", padx=6)
            self.folder.pack(side="right")
            self.path(self.restored)
        else:
            self.path(self.summary["archive"] if self.summary else "")

    def path(self, path):
        self.location.set(str(path))
        self.field.xview_moveto(1)

    def latest(self):
        if self.stop is None and self.app.result:
            self.add_project(Path(self.app.result["project"]))

    def choose(self):
        folder = filedialog.askdirectory(parent=self.window, title="保管する試写フォルダー", mustexist=True)
        if folder:
            self.add_project(Path(folder))

    def add_project(self, folder):
        self.start("add", lambda progress: song_history.source_summary(folder, progress))

    def discard(self):
        selection = self.items.curselection()
        if self.stop is not None or self.mode != "pack" or not selection:
            return
        index = selection[0]
        del self.sources[index]
        self.refresh(index)

    def browse(self):
        selected = filedialog.askopenfilename(parent=self.window, title="保管した履歴を開く",
                                              filetypes=[("試写の履歴", "*.orpheus"), ("すべて", "*")])
        if selected:
            self.summary = self.restored = None
            self.refresh()
            self.start("open", lambda progress: _verified(Path(selected), progress))

    def perform(self):
        if self.stop is not None:
            return
        if self.mode == "pack":
            if not self.sources:
                return
            path = filedialog.asksaveasfilename(parent=self.window, title="新しい履歴ファイルの保存先",
                                               defaultextension=".orpheus", filetypes=[("試写の履歴", "*.orpheus")],
                                               confirmoverwrite=False)
            if path:
                projects = [s["project"] for s in self.sources]

                def save(progress):
                    summary = song_history.pack(path, projects, progress)
                    return summary, _stamp(Path(path))

                self.start("pack", save)
        else:
            selection = self.items.curselection()
            summary = self.summary
            if not selection or summary is None:
                return
            archive = Path(summary["archive"])
            stamp = self.stamp
            dest = filedialog.askdirectory(parent=self.window, title="復元先の新しいフォルダーを作る場所", mustexist=True)
            if not dest or self.stop is not None:
                return
            if self.mode != "restore" or self.summary is not summary or self.items.curselection() != selection:
                self.changed()
                self.status.configure(text="選択が変わりました。復元する版を確認し、もう一度復元してください。", fg=GOLD)
                return
            revision = selection[0] + 1
            out = Path(dest) / f"Orpheus-{revision:02}-{secrets.token_hex(3)}"
            self.restored = None

            def restore(progress):
                if _stamp(archive) != stamp:
                    raise PipelineError("検査後に履歴が変わりました。もう一度開いてください。")
                return song_history.restore(archive, revision, out, progress)

            self.start("restore", restore)

    def open_folder(self):
        import webbrowser
        if self.stop is not None or self.restored is None:
            return
        if not webbrowser.open(self.restored.as_uri()):
            messagebox.showinfo("復元先", str(self.restored), parent=self.window)

    def edit(self):
        if self.stop is not None or self.restored is None:
            return
        self.close()
        self.app.result = {"project": str(self.restored), "review_page": str(self.restored / "review.html")}
        self.app.result_font = ""
        self.app.revise_result()
        self.app.show_result()

    def start(self, action, operation):
        if self.stop is not None:
            return
        stop = self.stop = threading.Event()
        for control in self.controls:
            control.configure(state="disabled")
        self.items.configure(state="disabled")
        for item in (self.action, self.folder, self.use):
            item.pack_forget()
        self.cancel.configure(state="normal")
        self.cancel.pack(side="right")
        self.status.configure(text="ファイルを確認しています", fg=MINT)

        def progress(message):
            if stop.is_set():
                raise PipelineError("中止しました。")
            self.queue.put(("progress", message.removeprefix("[history] ")))

        def worker():
            try:
                with process.apart():          # 動画の制作の中止で、履歴の検査まで止めない
                    result = operation(progress)
            except Exception as exc:
                self.queue.put(("error", str(exc) or type(exc).__name__))
            else:
                self.queue.put((action, result))

        threading.Thread(target=worker, name="orpheus-history").start()
        self.window.after(60, self.poll)

    def poll(self):
        while True:
            try:
                event, data = self.queue.get_nowait()
            except queue.Empty:
                self.window.after(60, self.poll)
                return
            if event == "progress":
                if self.stop is not None and not self.stop.is_set():
                    self.status.configure(text=data)
                continue
            self.stop = None
            self.cancel.configure(state="disabled")
            self.cancel.pack_forget()
            for control in self.controls:
                control.configure(state="normal")
            self.items.configure(state="normal")
            self.changed()
            if event == "error":
                self.status.configure(text="処理は完了していません。", fg=GOLD)
                messagebox.showwarning("試写の履歴", data, parent=self.window)
            elif event == "add":
                if any(s["project"] == data["project"] for s in self.sources):
                    self.status.configure(text="すでに一覧にある試写です。", fg=GOLD)
                else:
                    self.sources.append(data)
                    self.refresh()
            elif event == "restore":
                self.restored = Path(data["project"])
                self.restored_index = data["revision"] - 1
                self.changed()
                self.status.configure(text=f"第 {data['revision']} 版を新しいフォルダーに復元しました。")
            else:
                self.summary, self.stamp = data
                self.restored = None
                self.select("restore")
            return

    def cancel_run(self):
        if self.stop is None:
            return
        self.stop.set()
        self.cancel.configure(state="disabled")
        self.status.configure(text="中止を受け付けました。次の確認までお待ちください。", fg=GOLD)

    def close(self):
        if self.stop is None:
            self.window.destroy()
        else:
            messagebox.showinfo("処理中", "処理が終わるか、中止してから閉じてください。", parent=self.window)
