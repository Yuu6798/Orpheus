"""失敗の内容・直す所・次の手順・ログを、選んで写せる形で見せる窓。"""

import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk

from .i18n import message
from .start import explanation
from .start_ui import BG, FIELD, GOLD, INK, MUTED
from .start_words import Button


class ErrorDialog:
    def __init__(self, app, record):
        self.record = record
        self.text = explanation(record)
        self.window = win = tk.Toplevel(app.root, bg=BG, padx=18, pady=14)
        win.title(message("Orpheus  ·  完了していません"))
        win.transient(app.root)
        app.label(win, "処理は完了していません", GOLD, 13, True).pack(anchor="w")
        app.label(win, "直す所と次の手順を確認してください。文章は選んで写せます。", MUTED).pack(anchor="w", pady=(2, 8))
        buttons = tk.Frame(win, bg=BG)
        buttons.pack(side="bottom", fill="x", pady=(10, 0))

        def button(text, command, primary=False):
            return Button(buttons, text=text, command=command, bd=0, padx=13, pady=7, font=(app.face, 10, "bold"),
                             bg=GOLD if primary else "#283340", fg=BG if primary else INK, relief="flat", cursor="hand2")

        self.close = button("閉じる", win.destroy, True)
        self.close.pack(side="right")
        self.copy = button("全文をコピー", self.copy_text)
        self.copy.pack(side="left")
        self.open_log = button("ログを開く", self.show_log)
        if record["log"] and Path(record["log"]).is_file():
            self.open_log.pack(side="left", padx=8)
        area = tk.Frame(win, bg=FIELD)
        area.pack(fill="both", expand=True)
        self.body = tk.Text(area, width=78, height=min(20, 3 + sum(1 + len(line) // 60 for line in self.text.splitlines())),
                            wrap="word", bg=FIELD, fg=INK, bd=0, padx=12, pady=10, font=(app.face, 10), highlightthickness=0)
        scroll = ttk.Scrollbar(area, orient="vertical", command=self.body.yview)
        self.body.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.body.pack(side="left", fill="both", expand=True)
        self.body.insert("1.0", self.text)
        # 書き換えだけを断る。選択とコピーのキーは通す
        self.body.bind("<Key>", lambda event: None if int(event.state) & 0x4 or event.keysym in ("Up", "Down", "Prior", "Next", "Tab") else "break")
        self.body.bind("<<Paste>>", lambda event: "break")
        self.body.bind("<<Cut>>", lambda event: "break")
        win.bind("<Escape>", lambda event: win.destroy())
        self.close.focus_set()

    def copy_text(self):
        self.window.clipboard_clear()
        self.window.clipboard_append(self.text)

    def show_log(self):
        webbrowser.open(Path(self.record["log"]).as_uri())
