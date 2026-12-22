"""制作画面（Tk）の部品と案内を、選ばれた言葉で出す。文の組み立ては各画面の日本語のままで、出す所だけを置き換える。"""

import tkinter as tk
from tkinter import filedialog as _files
from tkinter import messagebox as _notices

from .i18n import message


class _Words:
    # いつも tk の部品と一緒に継ぐ。super() はその部品になる
    def __init__(self, master=None, **options):
        super().__init__(master, **self._words(options))  # ty: ignore[too-many-positional-arguments]

    def configure(self, cnf=None, **options):
        return super().configure(cnf, **self._words(options))  # ty: ignore[missing-attribute]

    @staticmethod
    def _words(options):
        return {**options, "text": message(options["text"])} if "text" in options else options


class Label(_Words, tk.Label):
    pass


class Button(_Words, tk.Button):
    pass


class Checkbutton(_Words, tk.Checkbutton):
    pass


class _Dialogs:
    """標準のダイアログ。題と本文、ファイルの種類の名前だけを置き換える。"""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        function = getattr(self._module, name)

        def show(*texts, **options):
            if "title" in options:
                options["title"] = message(options["title"])
            if "filetypes" in options:
                options["filetypes"] = [(message(label), pattern) for label, pattern in options["filetypes"]]
            return function(*(message(text) for text in texts), **options)
        return show


filedialog = _Dialogs(_files)
messagebox = _Dialogs(_notices)
