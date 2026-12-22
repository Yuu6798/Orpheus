"""S3 互換 / R2 などの物置きを経由する 4 本の道の設定。

URL は環境変数から読み、設定・台帳・計画には名前だけを残す（事前署名 URL はそれ自体が鍵になる）。
"""

import os

from .agent import require
from .common import document
from .providers import argv_of

LEGS = {"input": ("input_upload", "input_fetch"), "output": ("output_upload", "output_fetch")}


class Relay:
    def __init__(self, doc):
        require(doc and set(doc) <= {leg for pair in LEGS.values() for leg in pair}, "物置きの設定の項目が不正です")
        self.doc, self.pairs = doc, []
        for name, pair in LEGS.items():
            have = [leg in doc for leg in pair]
            require(all(have) or not any(have), f"{pair[0]} と {pair[1]} は一緒に指定してください")
            if all(have):
                self.pairs.append(name)
        for name, leg in doc.items():
            require(isinstance(leg, dict) and set(leg) in ({"urls_env"}, {"command"}), f"{name} は urls_env か command です")
            if "command" in leg:
                words = argv_of(leg["command"], f"{name}.command")
                require(any("{file}" in w for w in words) and any("{name}" in w for w in words),
                        f"{name}.command には {{file}} と {{name}} が要ります")

    def pair(self, name, bundle, tag, count):
        """(送る側, 受け取る側)。URL は断片 1 個につき 1 本を、順に使う。"""
        out = []
        for leg in (self.doc[key] for key in LEGS[name]):
            if "command" in leg:
                out.append({"command": [w.replace("{job}", bundle.id).replace("{tag}", tag) for w in leg["command"]]})
                continue
            urls = os.environ.get(leg["urls_env"], "").split()
            require(len(urls) >= count, f"{leg['urls_env']} に断片の数（{count}）だけ URL が要ります（今は {len(urls)}）")
            out.append({"urls": urls})
        return out


def load_relay(path):
    return None if path is None else Relay(document(path))
