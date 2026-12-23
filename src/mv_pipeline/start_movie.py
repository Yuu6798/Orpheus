"""Desktop handoff between an edited cue sheet and a local MP4."""

import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk

from . import cue_base
from .cli_commands.lipsync import _mouth
from .fx.overlay import IMAGE_SUFFIXES
from .i18n import message
from .io import PipelineError, read_json
from .start import Request
from .start_ui import BG, FIELD, GOLD, INK, MINT, MUTED, PANEL
from .start_words import Button, Checkbutton, filedialog, messagebox


class MovieForm:
    def __init__(self, app):
        self.app = app
        self.tabs = tk.Frame(app.main, bg=PANEL)
        for column in range(2):
            self.tabs.columnconfigure(column, weight=1, uniform="cue")
        self.edit = app.button(self.tabs, "時刻を直す", lambda: app.select("cues"))
        self.edit.grid(row=0, column=0, sticky="ew")
        self.movie = app.button(self.tabs, "動画にする", lambda: app.select("movie"))
        self.movie.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self.panel = box = tk.Frame(app.main, bg=PANEL)
        box.columnconfigure(1, weight=1)
        for row, key, title, tip in (
            (0, "movie_sheet", "編集した台本", "cues.edited.json　/　発音、文字または両方"),
            (1, "movie_base", "背景", "口や文字を描く前の静止画、または固定 fps の動画"),
            (3, "movie_audio", "音源", "編集時と同じ音源"),
            (4, "movie_font", "フォント", "自動選択　/　文字があるときのみ"),
            (6, "movie_track", "口の移動", "動く顔用の JSON　/　使うときは固定位置を空欄に"),
        ):
            app.paths[key] = ""
            app.rows[key] = app._file_row(key, title, tip, row, parent=box)

        self.silent = tk.BooleanVar(app.root, False)
        self.mute = Checkbutton(box, text="音声なしで試写する", variable=self.silent, command=self.sound,
                                   fg=INK, bg=PANEL, activeforeground=INK, activebackground=PANEL,
                                   selectcolor=FIELD, font=(app.face, 10), bd=0)
        self.mute.grid(row=2, column=0, columnspan=4, sticky="w", pady=3)
        app.controls.append(self.mute)

        def entry(parent, name, variable, width=6):
            app.label(parent, name, MUTED).pack(side="left", padx=(0, 6))
            field = tk.Entry(parent, textvariable=variable, width=width, font=(app.face, 10), justify="center",
                             bg=FIELD, fg=INK, insertbackground=INK, disabledbackground=FIELD, bd=0)
            field.pack(side="left", padx=(0, 11), ipady=6)
            app.controls.append(field)

        fixed = tk.Frame(box, bg=PANEL)
        fixed.grid(row=5, column=0, columnspan=4, sticky="ew", pady=5)
        self.coords = [tk.StringVar(app.root) for _ in range(3)]
        for name, var in zip(("口の中心 X", "Y", "幅"), self.coords, strict=True):
            entry(fixed, name, var)
        self.pick = app.button(fixed, "画像で位置を決める", self.pick_mouth)
        self.pick.pack(side="left")
        self.clear = app.button(fixed, "固定を解除", lambda: self.locate(("", "", "")))
        self.clear.pack(side="left", padx=5)
        options = tk.Frame(box, bg=PANEL)
        options.grid(row=7, column=0, columnspan=4, sticky="ew", pady=(5, 3))
        self.fps = tk.StringVar(app.root, "24")
        self.frames = tk.StringVar(app.root)
        self.strength = tk.StringVar(app.root)
        entry(options, "fps", self.fps, 8)
        entry(options, "コマ数（自動）", self.frames, 8)
        entry(options, "発音の強さ（0〜1）", self.strength)
        app.label(box, "文字だけの台本では口の指定は不要です。時刻や位置は自動補正しません。", MUTED, 9).grid(
            row=8, column=0, columnspan=4, sticky="w", pady=(3, 10))

    def select(self, mode):
        self.panel.grid_remove()
        if mode in ("cues", "movie"):
            self.tabs.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 8))
            for name, button in (("cues", self.edit), ("movie", self.movie)):
                button.configure(bg=MINT if mode == name else "#283340", fg=BG if mode == name else INK)
        else:
            self.tabs.grid_remove()

    def show(self):
        self.panel.grid(row=1, column=0, columnspan=4, rowspan=4, sticky="ew")
        self.sound()

    def sound(self):
        audio = self.app.rows["movie_audio"]
        if self.silent.get():
            audio.grid_remove()
        else:
            audio.grid()

    def from_editor(self):
        app = self.app
        sheet = filedialog.askopenfilename(parent=app.root, title="編集画面で保存した cues.edited.json を選ぶ",
                                           filetypes=[("台本 JSON", "*.json")])
        if not sheet:
            return
        result = app.cue_result
        audio = Path(result["project"]) / "audio.wav" if result["audio_copied"] else ""
        app.set_path("movie_sheet", sheet)
        app.set_path("movie_audio", str(audio))
        self.silent.set(False)
        self.fps.set(str(result["fps"]))
        self.frames.set("")
        if not result["mora"]:
            self.locate(("", "", ""))
            self.strength.set("")
            app.set_path("movie_track", "")
        if not result["glyphs"]:
            app.set_path("movie_font", "")
        app.select("movie")

    def locate(self, values):
        for var, value in zip(self.coords, values, strict=True):
            var.set(str(value))

    def pick_mouth(self):
        base = self.app.paths["movie_base"]
        if not base:
            messagebox.showinfo("口の位置", "先に背景の静止画を選んでください。", parent=self.app.root)
            return
        if self.app.paths["movie_track"]:
            messagebox.showinfo("口の位置", "固定位置を使うときは口の移動を解除してください。", parent=self.app.root)
            return
        try:
            if Path(base).suffix.lower() in IMAGE_SUFFIXES:
                image, changes = cue_base.upright(base)
                self.picker = MouthPicker(self, image, note=cue_base.describe(changes))
            else:
                info = cue_base.video_info(base)
                index = min(info["frames"] - 1, self.first_voice(info["fps"]))
                self.picker = MouthPicker(self, cue_base.video_frame(base, index, info), video=(base, info, index))
        except (OSError, Image.DecompressionBombError):
            messagebox.showinfo("口の位置", "背景を開けません。ファイルを確認するか、座標を数値で指定してください。", parent=self.app.root)
        except (PipelineError, ValueError) as exc:
            messagebox.showinfo("口の位置", str(exc), parent=self.app.root)

    def first_voice(self, fps):
        """台本の最初の発音のコマ。読めなければ先頭。"""
        try:
            rows = read_json(self.app.paths["movie_sheet"])
            return round(min(row["mora"][0][1] for row in rows if row.get("mora")) * fps)
        except (OSError, PipelineError, KeyError, IndexError, TypeError, ValueError):
            return 0

    def request(self):
        path = self.app.paths
        silent = self.silent.get()
        x, y, width = self.coords
        return Request(destination=Path(path["destination"]), mode="movie", lyrics=path["movie_sheet"],
                       base=path["movie_base"], audio="" if silent else path["movie_audio"], silent=silent,
                       font=path["movie_font"], fps=self.fps.get(), frames=self.frames.get(),
                       mouth=(x.get(), y.get(), width.get()), track=path["movie_track"], strength=self.strength.get())


class MouthPicker:
    """Place the same reference cel used for rendering, with coordinates in the original image."""

    def __init__(self, form, image, *, note="", video=None):
        self.form, self.video, self.pending = form, video, None
        app = form.app
        self.size = w, h = image.size
        if max(self.size) < 4:
            raise ValueError("口の幅は最小 4 ピクセルです。大きな背景を選んでください。")
        scale = min(2., min(960, max(260, app.root.winfo_screenwidth() - 128)) / w,
                    min(620, max(100, app.root.winfo_screenheight() - 298 - (66 if video else 0) - (26 if note else 0))) / h)
        self.view = vw, vh = max(1, round(w * scale)), max(1, round(h * scale))
        self.window = win = tk.Toplevel(app.root, bg=BG, padx=12, pady=12)
        win.transient(app.root)
        win.title(message("口の位置  ·  Orpheus"))
        win.resizable(False, False)
        app.label(win, "口角の中点をクリック　／　矢印で 1 ピクセルずつ移動", INK).pack(anchor="w", pady=(0, 8))
        if note:
            app.label(win, note + "した画像で位置を決めます。元のファイルは変えません。", GOLD, 9).pack(anchor="w", pady=(0, 6))
        self.canvas = tk.Canvas(win, width=vw, height=vh, bg=PANEL, cursor="crosshair", highlightthickness=0)
        self.canvas.pack()
        self.background = self.canvas.create_image(0, 0, anchor="nw")
        self.show(image)
        self.frame = tk.IntVar(win, video[2] if video else 0)
        if video:
            # 固定位置なので、口が動く動画では移動台本のほうが合う
            self.times = app.label(win, "", MUTED)
            self.times.pack(fill="x", pady=(8, 0))
            self.seek = tk.Scale(win, from_=0, to=max(0, video[1]["frames"] - 1), orient="horizontal", showvalue=False,
                                 variable=self.frame, command=self.choose_frame, bg=GOLD, fg=INK, activebackground=MINT,
                                 troughcolor="#405664", highlightthickness=0, bd=0, takefocus=False)
            self.seek.pack(fill="x", pady=(4, 0))
            self.label_frame()
        try:
            x, y, width = [int(var.get()) for var in form.coords]
            if not (0 <= x < w and 0 <= y < h and 4 <= width <= max(self.size)):
                raise ValueError
        except ValueError:
            x, y, width = w // 2, h // 2, max(4, round(min(self.size) / 6))
        self.x, self.y = x, y
        self.width = tk.IntVar(win, width)
        self.note = app.label(win, "", MINT)
        self.note.pack(fill="x", pady=(8, 0))
        self.scale = tk.Scale(win, from_=4, to=max(self.size), orient="horizontal", showvalue=False,
                              variable=self.width, command=self.preview, bg=MINT, fg=INK, activebackground=GOLD,
                              troughcolor="#405664", highlightthickness=0, bd=0, takefocus=False)
        self.scale.pack(fill="x", pady=(5, 8))
        buttons = tk.Frame(win, bg=BG)
        buttons.pack(fill="x")
        Button(buttons, text="戻る", bg=PANEL, fg=INK, bd=0, padx=12, pady=6, font=(app.face, 10),
                  command=win.destroy).pack(side="left")
        self.apply = Button(buttons, text="この位置にする", bg=GOLD, fg=BG, bd=0, padx=16, pady=6,
                               font=(app.face, 10, "bold"), command=self.accept)
        self.apply.pack(side="right")
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<B1-Motion>", self.click)
        for key, dx, dy in (("Up", 0, -1), ("Down", 0, 1), ("Left", -1, 0), ("Right", 1, 0)):
            win.bind("<" + key + ">", lambda event, u=dx, v=dy: self.move(self.x + u, self.y + v))
        win.bind("<Return>", lambda event: self.accept())
        win.bind("<Escape>", lambda event: win.destroy())
        self.preview()
        win.grab_set()
        self.canvas.focus_set()

    def show(self, image):
        self.photo = ImageTk.PhotoImage(image.resize(self.view, Image.Resampling.LANCZOS), master=self.window)
        self.canvas.itemconfigure(self.background, image=self.photo)

    def label_frame(self, problem=""):
        if not self.video:
            return
        index = self.frame.get()
        self.times.configure(text=problem or f"見るコマ　{index}　（{index / self.video[1]['fps']:.2f} 秒）　口が動く動画では「口の移動」の台本を使います")

    def choose_frame(self, _value=None):
        """つまみを止めてから 1 コマだけ読む。"""
        if self.pending:
            self.window.after_cancel(self.pending)
        self.pending = self.window.after(180, self.load_frame)
        self.label_frame()

    def load_frame(self):
        self.pending = None
        if not self.video:
            return
        path, info, _ = self.video
        try:
            self.show(cue_base.video_frame(path, self.frame.get(), info))
        except (OSError, PipelineError) as exc:
            self.label_frame(str(exc))

    def click(self, event):
        w, h = self.size
        vw, vh = self.view
        self.move(round(event.x * w / vw), round(event.y * h / vh))

    def move(self, x, y):
        self.x = min(self.size[0] - 1, max(0, x))
        self.y = min(self.size[1] - 1, max(0, y))
        self.preview()

    def preview(self, _value=None):
        width = self.width.get()
        sx, sy = (d / n for d, n in zip(self.view, self.size, strict=True))
        cel = _mouth({"A": 1, "I": 0, "U": 0, "E": 0, "O": 0, "M": 0}, max(4, round(width * sx)))
        self.cel = ImageTk.PhotoImage(cel, master=self.window)
        self.canvas.delete("mouth")
        self.canvas.create_image(round(self.x * sx) - cel.width // 2, round(self.y * sy) - round(.32 * cel.height),
                                 image=self.cel, anchor="nw", tags="mouth")
        self.note.configure(text=f"X {self.x}　Y {self.y}　　口の幅 {width} px　　「あ」の見本")

    def accept(self):
        self.form.locate((self.x, self.y, self.width.get()))
        self.window.destroy()
