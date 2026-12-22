"""The optional single-window file picker for Orpheus. No server, browser plug-in or separate renderer."""
import queue
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk

from PIL import ImageTk

from .i18n import message
from .song_demo import _landscape
from .song_performance import summary
from .start import Request, cancel, describe_progress, explain, run
from .start_bench import Bench
from .start_words import Button, Checkbutton, Label, filedialog, messagebox

BG, PANEL, FIELD, STROKE = "#101419", "#1a2028", "#11171e", "#35404d"
INK, MUTED, MINT, GOLD = "#f4f7fb", "#aab8c9", "#7ce4d1", "#ffda88"
SIZES = {"自動 / 前回のまま": "", "横  640 × 360": "640x360", "横  1280 × 720": "1280x720",
         "横  1920 × 1080": "1920x1080", "縦  360 × 640": "360x640", "縦  720 × 1280": "720x1280"}
MOTION = {"標準 / 前回のまま": "", "浮き上がる": "float", "強調する": "impact", "残像を重ねる": "echo", "静止": "still"}
ANCHOR = {"標準 / 前回のまま": "", "下": "lower", "中央": "center", "上": "upper"}
SOUNDS = "*.wav *.mp3 *.m4a *.flac *.ogg *.aac"
FILES = {"audio": ("音源", SOUNDS),
         "cue_sheet": ("発音または文字の台本", "*.json"), "cue_audio": ("試聴用の音源", SOUNDS),
         "movie_sheet": ("編集した台本", "*.json"), "movie_audio": ("書き出す音源", SOUNDS),
         "movie_base": ("背景の画像・動画", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.mp4 *.mov *.mkv *.webm"),
         "movie_font": ("文字のフォント", "*.ttf *.ttc *.otf"), "movie_track": ("口の移動台本", "*.json"),
         "lyrics": ("歌詞または時刻表", "*.lrc *.txt *.json"), "font": ("フォント", "*.ttf *.ttc *.otf"),
         "images": ("静止画", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")}


class Window:
    def __init__(self, root):
        self.root = root
        root.title(message("Orpheus  |  歌詞付き MV"))
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.face = "Yu Gothic UI" if root.tk.call("tk", "windowingsystem") == "win32" else "TkDefaultFont"
        self.mode = ""
        self.paths = {key: "" for key in ("audio", "lyrics", "previous", "font", "cue_sheet", "cue_audio")}
        self.paths["destination"] = str((Path.cwd() / "projects").absolute())
        self.images = []
        self.reviewed = tk.BooleanVar(root, False)
        self.events = queue.SimpleQueue()
        self.stop = None
        self.result = None
        self.cue_result = None
        self.movie_result = None
        self.error = None
        self.bench = Bench(lambda *event: self.bench_events.put(event))
        self.bench_events = queue.SimpleQueue()
        self.bench_timer = None
        self.result_font = ""
        self.history = None
        self.buttons = {}
        self.pick_buttons = {}
        self.entries = {}
        self.options = []
        self.forms = {}
        self.controls: list[tk.Widget] = []
        self._style()

        head = tk.Frame(root, bg=BG)
        head.pack(fill="x", padx=24, pady=(15, 12))
        logo = tk.Canvas(head, width=32, height=32, bg=BG, highlightthickness=0)
        logo.pack(side="left")
        for i, r in enumerate((4, 10, 14, 7, 3)):
            logo.create_line(3 + 6*i, 16-r, 3 + 6*i, 16+r, width=3, capstyle="round", fill=GOLD)
        self.label(head, "Orpheus", INK, 17, True).pack(side="left", padx=(8, 18))
        self.label(head, "歌詞付き MV を作る", MUTED, 11).pack(side="left")
        self.history_button = self.button(head, "試写の履歴", self.open_history)
        self.history_button.pack(side="right", padx=(8, 0))
        # 処理の間も開ける。同じフォルダーを使う処理とは、保存先のロックで分かれる
        self.bench_button = self.button(head, "ワークベンチ", self.open_bench)
        self.controls.remove(self.bench_button)
        self.bench_button.pack(side="right", padx=(14, 0))
        self.label(head, "●  この端末で処理", MINT).pack(side="right")

        modes = tk.Frame(root, bg=BG)
        modes.pack(fill="x", padx=24, pady=(0, 12))
        for i, (key, name) in enumerate((("demo", "デモを試す"), ("new", "手元の素材で作る"),
                                         ("revise", "前の試写を直す"), ("cues", "発音と文字"))):
            modes.columnconfigure(i, weight=1, uniform="modes")
            b = self.button(modes, name, lambda m=key: self.select(m))
            b.grid(row=0, column=i, sticky="ew", padx=(0 if not i else 6, 0))
            self.buttons[key] = b

        body = tk.Frame(root, bg=PANEL)
        self.viewport = tk.Canvas(body, bg=PANEL, highlightthickness=0, width=1, height=1, takefocus=False)
        self.viewport.pack(side="left", fill="both", expand=True)
        self.scrollbar = ttk.Scrollbar(body, orient="vertical", command=self.viewport.yview)
        self.viewport.configure(yscrollcommand=self.scrollbar.set)
        self.main = tk.Frame(self.viewport, bg=PANEL, padx=16, pady=12)
        self.panel = self.viewport.create_window(0, 0, window=self.main, anchor="nw")
        self.main.columnconfigure(1, weight=1)
        demo = self.demo = tk.Frame(self.main, bg=PANEL)
        self.label(demo, "月から朝へ、12 秒のデモ", INK, 13, True).pack(anchor="w")
        self.label(demo, "3 枚の風景と合成音に歌詞を重ねます。歌声は含みません。", MUTED).pack(anchor="w", pady=(2, 7))
        strip = tk.Frame(demo, bg=PANEL)
        strip.pack(fill="x")
        self.posters = []
        for i in range(3):
            photo = ImageTk.PhotoImage(_landscape(i, False).resize((214, 120)), master=root)
            self.posters.append(photo)
            tk.Label(strip, image=photo, bg=PANEL, bd=0).pack(side="left", expand=True)
        self.rows = {}
        for row, key, name, tip in (
            (0, "audio", "音源", "WAV、MP3 など"), (0, "previous", "前の試写", "result.json のあるフォルダー"),
            (1, "lyrics", "歌詞", "LRC、時刻表 JSON、試写用テキスト"),
            (1, "cue_sheet", "台本", "mora または glyphs がある JSON"),
            (2, "cue_audio", "試聴用音源", "WAV、MP3 など（任意）"),
            (3, "font", "フォント", "自動選択  /  任意"), (5, "destination", "保存先", ""),
        ):
            self.rows[key] = self._file_row(key, name, tip, row)

        images = self.image_row = tk.Frame(self.main, bg=PANEL)
        self.image_title = self.label(images, "画像", MUTED)
        self.image_title.configure(width=10)
        self.image_title.pack(side="left", anchor="n", pady=5)
        self.thumbs = tk.Listbox(images, height=3, activestyle="none", selectbackground="#28565c", selectforeground=INK,
                                 bg=FIELD, fg=INK, bd=0, exportselection=False, highlightthickness=1,
                                 highlightbackground=STROKE, font=(self.face, 10))
        self.thumbs.pack(side="left", fill="both", expand=True, padx=(12, 8))
        scroll = ttk.Scrollbar(images, orient="vertical", command=self.thumbs.yview)
        scroll.pack(side="left", fill="y")
        self.thumbs.configure(yscrollcommand=scroll.set)
        self.controls.append(self.thumbs)
        for label, callback in (("追加", lambda: self.pick("images")), ("↑", lambda: self.move(-1)),
                                ("↓", lambda: self.move(1)), ("削除", lambda: self.move(0))):
            self.button(images, label, callback).pack(side="left", padx=(4, 0))

        self.cue_fields = tk.Frame(self.main, bg=PANEL)
        pace = tk.Frame(self.cue_fields, bg=PANEL)
        pace.pack(fill="x", pady=(4, 10))
        self.label(pace, "1 コマの基準", MUTED).pack(side="left")
        self.cue_fps = tk.StringVar(root, "24")
        self.cue_rate = tk.Entry(pace, textvariable=self.cue_fps, width=8, font=(self.face, 10), justify="center",
                                 bg=FIELD, fg=INK, insertbackground=INK, bd=0)
        self.cue_rate.pack(side="left", padx=12, ipady=6)
        self.controls.append(self.cue_rate)
        self.label(pace, "fps　描画時と同じ値を指定します", MUTED).pack(side="left")
        for text in ("発音と文字を別々に動かすための編集画面を作ります。",
                     "試写の行ごとの時刻は「前の試写を直す」で扱います。",
                     "MP3 などは WAV に直して入れます。元の WAV と頭が数十 ms ずれることがあります。",
                     "台本の内容と選んだ音源は保存先にコピーされます。"):
            self.label(self.cue_fields, text, MUTED).pack(anchor="w", pady=(0, 3))

        from .start_movie import MovieForm
        self.movie = MovieForm(self)

        settings = self.settings = tk.Frame(self.main, bg=PANEL)
        settings.grid(row=4, column=0, columnspan=4, sticky="ew", pady=(3, 11))
        for i, (label, values) in enumerate((("画面サイズ", SIZES), ("文字の動き", MOTION), ("文字の位置", ANCHOR))):
            settings.columnconfigure(i, weight=1, uniform="settings")
            group = tk.Frame(settings, bg=PANEL)
            group.grid(row=0, column=i, padx=(8 if i else 0, 0), sticky="ew")
            self.label(group, label, MUTED, 9).pack(anchor="w", pady=(0, 2))
            field = ttk.Combobox(group, values=tuple(map(message, values)), state="readonly", font=(self.face, 10), width=12)
            field.pack(fill="x")
            field.current(0)
            self.options.append(field)
        bpm_frame = tk.Frame(settings, bg=PANEL)
        bpm_frame.grid(row=0, column=3, padx=(8, 0))
        self.bpm_label = self.label(bpm_frame, "BPM（任意）", MUTED, 9)
        self.bpm_label.pack(anchor="w", pady=(0, 2))
        self.bpm = tk.StringVar(root)
        self.tempo = tk.Entry(bpm_frame, width=10, bg=FIELD, fg=INK, bd=0, insertbackground=INK,
                              disabledbackground=FIELD, disabledforeground=MUTED, textvariable=self.bpm,
                              justify="center", font=(self.face, 10))
        self.tempo.pack(ipady=6)
        self.confirm = Checkbutton(self.main, variable=self.reviewed, command=self.update_action,
                                      text="この音源を聴き、歌詞と表示時刻を確認しました", bg=PANEL, fg=INK, activebackground=PANEL,
                                      activeforeground=INK, selectcolor=FIELD, font=(self.face, 10), anchor="w", bd=0)
        self.controls.append(self.confirm)

        actions = tk.Frame(root, bg=BG)
        actions.pack(side="bottom", fill="x", padx=24, pady=(12, 18))
        self.go = self.button(actions, "", self.begin, primary=True)
        self.go.pack(side="right")
        self.cancel = self.button(actions, "中止", self.cancel_run)
        self.open_review = self.button(actions, "再生と歌詞編集",
                                       lambda: self.open_result("video" if self.mode == "movie" else "review_page"))
        self.to_movie = self.button(actions, "保存した台本を試写", self.movie.from_editor)
        self.open_folder = self.button(actions, "出力先を開く", lambda: self.open_result("project"))
        self.revise = self.button(actions, "この結果を直す", self.revise_result)
        foot = tk.Frame(root, bg=BG)
        foot.pack(fill="x", side="bottom")
        self.status = self.label(foot, "", MINT)
        self.status.pack(anchor="w", padx=24, pady=(11, 0))
        track = tk.Frame(foot, bg=STROKE, height=4)
        track.pack(fill="x", padx=24, pady=(7, 0))
        self.gauge = tk.Frame(track, bg=MINT)
        self.progress(0)
        body.pack(fill="both", expand=True, padx=24)
        # Keep the navigation, status and actions visible even on short screens.
        heights, widths = [], []
        for mode in ("new", "revise", "movie", "cues", "demo"):
            self.select(mode)
            root.update_idletasks()
            heights.append(self.main.winfo_reqheight())
            widths.append(max(root.winfo_reqwidth(), self.main.winfo_reqwidth() + 48))
        self.viewport.configure(height=max(heights))
        root.update_idletasks()
        natural = root.winfo_reqheight()
        available = min(root.maxsize()[1], root.winfo_screenheight() - 112)
        height = min(natural, max(360, available))
        width = max(766, max(widths) + self.scrollbar.winfo_reqwidth())
        root.minsize(width, min(height, natural - max(heights) + 175))
        root.geometry(f"{width}x{height}")
        self.viewport.bind("<Configure>", self._fit)
        root.bind("<MouseWheel>", self._wheel, add="+")
        if root.tk.call("tk", "windowingsystem") == "x11":
            root.bind("<Button-4>", self._wheel, add="+")
            root.bind("<Button-5>", self._wheel, add="+")
        root.bind("<FocusIn>", self._reveal, add="+")
        self._fit()

    def _fit(self, event=None):
        canvas = self.viewport
        visible = canvas.winfo_height()
        needed = self.main.winfo_reqheight()
        height = max(needed, visible)
        width = canvas.winfo_width()
        if needed > visible:
            if not self.scrollbar.winfo_manager():
                self.scrollbar.pack(side="right", fill="y")
        elif self.scrollbar.winfo_manager():
            self.scrollbar.pack_forget()
        canvas.itemconfigure(self.panel, width=width, height=height)
        canvas.configure(scrollregion=(0, 0, width, height))

    def _wheel(self, event):
        if event.widget is self.thumbs or event.widget in self.options:
            return
        if self.scrollbar.winfo_manager():
            up = event.num == 4 or (event.num != 5 and event.delta > 0)
            self.viewport.yview_scroll(-2 if up else 2, "units")

    def _reveal(self, event):
        # Tab / Shift-Tab should never leave a focused control outside the viewport.
        widget = event.widget
        if not str(widget).startswith(str(self.main) + "."):
            return
        top = widget.winfo_rooty() - self.main.winfo_rooty()
        bottom = top + widget.winfo_height()
        canvas = self.viewport
        y, size = canvas.canvasy(0), canvas.winfo_height()
        if top < y or bottom > y + size:
            target = top - 6 if top < y else bottom + 6 - size
            canvas.yview_moveto(target / self.main.winfo_height())

    def progress(self, step):
        self.gauge.place(relheight=1, relwidth=step / 5)

    def _style(self):
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TCombobox", padding=5, arrowcolor=INK, bordercolor=STROKE, background=FIELD, lightcolor=FIELD, darkcolor=FIELD)
        style.map("TCombobox", fieldbackground=[("readonly", FIELD)], foreground=[("readonly", INK)],
                  selectbackground=[("readonly", FIELD)], selectforeground=[("readonly", INK)])

    def label(self, parent, text, fg=INK, size=10, bold=False):
        return Label(parent, text=text, bg=parent["bg"], fg=fg, font=(self.face, size, "bold" if bold else "normal"),
                        bd=0, padx=0, pady=0, anchor="w")

    def button(self, parent, text, command, primary=False):
        button = Button(parent, text=text, command=command, cursor="hand2", bg=GOLD if primary else "#283340",
                           fg=BG if primary else INK, activebackground=MINT, activeforeground=BG, bd=0,
                           padx=13, pady=7, highlightthickness=1, highlightbackground=BG, highlightcolor=GOLD,
                           font=(self.face, 10, "bold"), relief="flat")
        if not primary:
            self.controls.append(button)
        return button

    def _file_row(self, key, title, placeholder, row, *, parent=None):
        f = tk.Frame(parent if parent is not None else self.main, bg=PANEL)
        f.grid(row=row, column=0, columnspan=4, sticky="ew", pady=3)
        key_label = self.label(f, title, MUTED)
        key_label.configure(width=10)
        key_label.pack(side="left")
        field = tk.Frame(f, bg=FIELD, padx=8)
        field.pack(side="left", fill="both", expand=True, padx=(12, 8))
        text = tk.StringVar(self.root)
        entry = tk.Entry(field, state="readonly", readonlybackground=FIELD, font=(self.face, 10), width=10,
                         bd=0, highlightthickness=1, highlightcolor=MINT, highlightbackground=FIELD,
                         textvariable=text, exportselection=False)
        entry.pack(fill="both", expand=True)
        entry.bind("<Configure>", lambda e: entry.xview_moveto(1 if self.paths[key] else 0))
        self.entries[key] = (entry, text, placeholder)
        self.pick_buttons[key] = self.button(f, "選ぶ", lambda: self.pick(key))
        self.pick_buttons[key].pack(side="left")
        if key not in ("destination", "previous"):
            self.button(f, "解除", lambda: self.set_path(key, "")).pack(side="left", padx=(4, 0))
        self.set_path(key, self.paths[key])
        return f

    def open_bench(self):
        """編集・短い試写・ほかの命令をまとめたページを、保存先のフォルダーで開く。"""
        waiting = self.bench.running
        self.bench.open(Path(self.paths["destination"]))
        if not waiting:
            self.poll_bench()

    def poll_bench(self):
        try:
            event, data = self.bench_events.get_nowait()
        except queue.Empty:
            self.bench_timer = self.root.after(200, self.poll_bench)
            return
        if event == "failed":
            from .start_error import ErrorDialog
            self.error = ErrorDialog(self, data)
        elif self.stop is None:
            self.status.configure(fg=MINT, text=f"ワークベンチをブラウザで開きました（{data}）。この窓を閉じると一緒に終わります。"
                                  if event == "opened" else "ワークベンチを終了しました。")
        if event == "opened":
            self.poll_bench()

    def open_history(self):
        from .start_history import HistoryDialog

        if self.stop is None:
            if self.history and self.history.window.winfo_exists():
                self.history.window.lift()
            else:
                self.history = HistoryDialog(self)

    def revise_result(self):
        if self.stop is None and self.result is not None:
            self.select_revision(self.result["project"], self.result_font)

    def select_revision(self, folder, font=""):
        self.select("revise")
        self.set_path("font", font)
        self.set_path("previous", folder)
        self.set_path("lyrics", "")
        self.images = []
        self.refresh_images()
        for field in self.options:
            field.current(0)
        self.bpm.set("")
        self.status.configure(text="保存した timings.edited.json を「歌詞」で選んでください。", fg=MINT)

    def select(self, mode):
        if self.mode == mode or self.stop is not None:
            return
        if self.mode:
            self.forms[self.mode] = (self.paths["lyrics"], self.paths["font"], self.images,
                                     [f.current() for f in self.options], self.bpm.get())
        self.mode = mode
        self.viewport.yview_moveto(0)
        for name, button in self.buttons.items():
            active = mode == name or (mode == "movie" and name == "cues")
            button.configure(bg=MINT if active else "#283340", fg=BG if active else INK)
        self.movie.select(mode)
        for name in ("audio", "previous", "lyrics", "cue_sheet", "cue_audio"):
            self.rows[name].grid_remove()
        self.cue_fields.grid_remove()
        self.demo.grid_remove()
        self.confirm.grid_remove()
        self.image_row.grid_remove()
        self.reviewed.set(False)
        lyrics, font, self.images, picks, bpm = self.forms.get(mode, ("", "", [], [0, 0, 0], ""))
        self.set_path("font", font)
        self.set_path("lyrics", lyrics)
        self.refresh_images()
        for field, pick in zip(self.options, picks):
            field.current(pick)
        self.tempo.configure(state="disabled" if mode == "demo" else "normal")
        self.bpm_label.configure(text="BPM（空欄で継続）" if mode == "revise" else "BPM（任意）")
        self.bpm.set("120" if mode == "demo" else bpm)
        if mode in ("cues", "movie"):
            self.settings.grid_remove()
            self.rows["font"].grid_remove()
        else:
            self.settings.grid()
            self.rows["font"].grid()
        if mode == "movie":
            self.movie.show()
        elif mode == "cues":
            self.rows["cue_sheet"].grid()
            self.rows["cue_audio"].grid()
            self.cue_fields.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(3, 12))
        elif mode == "demo":
            self.demo.grid(row=0, column=0, columnspan=4, rowspan=3, sticky="ew", pady=(0, 7))
            if mode not in self.forms:
                self.options[0].current(1)
        else:
            self.rows["audio" if mode == "new" else "previous"].grid()
            self.rows["lyrics"].grid()
            self.image_title.configure(text="画像" if mode == "new" else "差し替え画像")
            self.image_row.grid(row=2, column=0, columnspan=4, sticky="ew", pady=5)
            self.confirm.grid(row=6, column=0, columnspan=4, sticky="w", pady=(5, 0))
            if mode == "revise" and self.result and not self.paths["previous"]:
                self.set_path("previous", self.result["project"])
        self.root.after_idle(self._fit)
        self.status.configure(text={"demo": "保存先に新しいフォルダーを作成します。完成後に動画の再生と歌詞の編集ができます。",
                                    "cues": "台本の時刻を調整し、保存した JSON を「動画にする」で試写できます。",
                                    "movie": "発音がある台本では口の位置を指定します。背景動画の音声は使いません。",
                                    "new": "画像は上から順に表示します。時刻のない歌詞は試写用に仮配置します。",
                                    "revise": "変えたい項目だけ選びます。歌詞と画像を空欄にすると前回の素材を使います。"}[mode], fg=MUTED)
        self.update_action()
        self.progress(5 if self.current_result() else 0)
        self.show_result()

    def update_action(self):
        title = "デモを作る" if self.mode == "demo" else "確認した時刻で書き出す" if self.reviewed.get() else "試写を作る"
        self.go.configure(text={"cues": "編集画面を作る", "movie": "台本から試写を作る"}.get(self.mode, title))

    def set_path(self, key, path):
        self.paths[key] = path
        entry, text, placeholder = self.entries[key]
        text.set(path or message(placeholder))
        entry.configure(fg=INK if path else MUTED, takefocus=bool(path))
        entry.xview_moveto(1 if path else 0)
        if key in ("audio", "previous", "lyrics"):
            self.reviewed.set(False)
            if hasattr(self, "go"):
                self.update_action()

    def pick(self, key):
        if key == "previous" or key == "destination":
            value = filedialog.askdirectory(parent=self.root, title="前回の出力フォルダー" if key == "previous" else "保存先")
        else:
            title, patterns = FILES[key]
            types = [(title, patterns), ("すべて", "*")]
            if key == "images":
                self.images.extend(filedialog.askopenfilenames(parent=self.root, title=title, filetypes=types))
                self.refresh_images(len(self.images) - 1)
                return
            value = filedialog.askopenfilename(parent=self.root, title=title, filetypes=types)
        if value:
            self.set_path(key, value)

    def refresh_images(self, index=0):
        self.thumbs.delete(0, "end")
        for i, path in enumerate(self.images):
            self.thumbs.insert("end", f"{i + 1:02}   {Path(path).name}")
        if self.images:
            index = max(0, min(index, len(self.images) - 1))
            self.thumbs.selection_set(index)
            self.thumbs.see(index)

    def move(self, delta):
        selected = self.thumbs.curselection()
        if not selected:
            return
        index = selected[0]
        if not delta:
            self.images.pop(index)
        elif 0 <= index + delta < len(self.images):
            self.images.insert(index + delta, self.images.pop(index))
        self.refresh_images(index + delta)

    def request(self):
        if self.mode == "movie":
            return self.movie.request()
        if self.mode == "cues":
            return Request(destination=Path(self.paths["destination"]), mode="cues", audio=self.paths["cue_audio"],
                           lyrics=self.paths["cue_sheet"], fps=self.cue_fps.get())
        size, motion, anchor = [list(options.values())[item.current()] for item, options in zip(self.options, (SIZES, MOTION, ANCHOR))]
        return Request(destination=Path(self.paths["destination"]), mode=self.mode,
                       audio=self.paths["audio"], previous=self.paths["previous"], lyrics=self.paths["lyrics"],
                       font=self.paths["font"], images=tuple(self.images), size=size, motion=motion,
                       anchor=anchor, bpm=self.bpm.get(), reviewed=self.reviewed.get())

    def busy(self, active):
        for control in self.controls + [self.go]:
            control.configure(state="disabled" if active else "normal")
        for field in self.options:
            field.configure(state="disabled" if active else "readonly")
        self.tempo.configure(state="disabled" if active or self.mode == "demo" else "normal")
        if active:
            self.go.pack_forget()
            self.to_movie.pack_forget()
            self.revise.pack_forget()
            self.open_review.pack_forget()
            self.open_folder.pack_forget()
            self.cancel.configure(state="normal")
            self.cancel.pack(side="right")
        else:
            self.cancel.configure(state="disabled")
            self.cancel.pack_forget()
            self.go.pack(side="right")

    def begin(self):
        if self.stop is not None:
            return
        request = self.request()
        self.pending_font = request.font
        self.stop = threading.Event()
        self.busy(True)
        self.progress(0)
        self.status.configure(fg=MINT, text="準備しています")
        threading.Thread(target=self.worker, args=(request, self.stop), name="orpheus-song").start()
        self.root.after(80, self.poll)

    def worker(self, request, stop):
        try:
            result = run(request, lambda msg: self.events.put(("progress", msg)), stop)
        except (Exception, SystemExit) as exc:
            self.events.put(("error", explain(exc)))
        else:
            self.events.put(("done", result))

    def poll(self):
        while True:
            try:
                event, data = self.events.get_nowait()
            except queue.Empty:
                self.root.after(80, self.poll)
                return
            if event == "progress":
                if self.stop is not None and not self.stop.is_set():
                    value, message = describe_progress(data)
                    if value is not None:
                        self.progress(value)
                        self.status.configure(text=message[:76])
                continue
            self.stop = None
            self.busy(False)
            self.reviewed.set(False)
            self.update_action()
            if event == "error":
                self.progress(0)
                self.status.configure(fg=GOLD, text="処理は完了していません。" + (" 下のボタンは前回の結果を開きます。" if self.current_result() else ""))
                if data["cancelled"]:
                    messagebox.showinfo("Orpheus", data["message"], parent=self.root)
                else:
                    from .start_error import ErrorDialog
                    self.error = ErrorDialog(self, data)
            elif self.mode == "movie":
                self.movie_result = data
                self.progress(5)
                sound = "音声あり" if data["audio"] else "無音"
                self.status.configure(text=f"試写版を保存しました　{data['frames']:,} コマ　{data['mora']} 音　"
                                      f"{data['glyphs']} 文字　{sound}", fg=MINT)
            elif self.mode == "cues":
                self.cue_result = data
                self.progress(5)
                self.status.configure(text=f"編集画面を作りました　{data['rows']} 行　{data['mora']} 音　{data['glyphs']} 文字", fg=MINT)
            else:
                self.result = data
                self.result_font = self.pending_font
                self.progress(5)
                name = {"unreviewed": "試写版", "user_confirmed": "確認後の動画", "synthetic_fixture": "合成デモ"}[data["review"]]
                note = "    拍の照合なし" if data["omitted"] else ""
                done = f"{name}を書き出しました    {data['size'][0]} × {data['size'][1]}    {data['lines']} 行{note}"
                self.status.configure(text=done + "\n" + summary(data["performance"]), fg=MINT)
            self.show_result()
            return

    def current_result(self):
        if self.mode == "movie":
            return self.movie_result
        return self.cue_result if self.mode == "cues" else self.result

    def show_result(self):
        # A cue sheet is never a song project. Keep the last output of each kind
        # available when switching modes or after a failed run.
        self.open_review.pack_forget()
        self.open_folder.pack_forget()
        self.revise.pack_forget()
        self.to_movie.pack_forget()
        if self.current_result():
            title = {"cues": "編集画面を開く", "movie": "試写を再生"}
            self.open_review.configure(text=title.get(self.mode, "再生と歌詞編集"))
            self.open_review.pack(side="left")
            self.open_folder.pack(side="left", padx=8)
            if self.mode == "cues":
                self.to_movie.pack(side="left")
            elif self.mode != "movie":
                self.revise.pack(side="left")

    def open_result(self, key):
        result = self.current_result()
        if self.stop is not None or not result or not result.get(key):
            return
        path = Path(result[key])
        if not path.exists() or not webbrowser.open(path.as_uri()):
            messagebox.showinfo("出力先", str(path), parent=self.root)

    def cancel_run(self):
        if self.stop is None:
            return
        self.stop.set()
        threading.Thread(target=cancel, args=(self.stop,), name="orpheus-cancel", daemon=True).start()
        self.cancel.configure(state="disabled")
        self.status.configure(text="中止しています。実行中の動画処理を止め、作りかけのファイルを片付けます。", fg=GOLD)

    def close(self):
        if self.history and self.history.window.winfo_exists():
            self.history.window.lift()
            return
        if self.stop is None:
            if self.bench.running:
                if not messagebox.askokcancel("ワークベンチ", "ワークベンチと、そこで動かしている処理も終わります。編集した版は残っています。", parent=self.root):
                    return
                self.bench.close()
                self.root.after_cancel(self.bench_timer)
            self.root.destroy()
        else:
            messagebox.showinfo("処理中", "処理を終えるか、中止してから閉じてください。", parent=self.root)
