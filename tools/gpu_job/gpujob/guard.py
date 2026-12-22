"""秘密の値が束に入るのを、詰める前に止める。見つけた値そのものは表示しない。

知られた形と、今の環境変数の値を探すだけで、すべての秘密を見つけられるわけではない。
"""

import os
import re

SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL", re.I)
FILE_NAME = re.compile(
    r"(^|/)(\.env(\.(?!example$|sample$).*)?|\.netrc|\.git-credentials|\.pgpass|id_(rsa|dsa|ecdsa|ed25519)|credentials|"
    r"[^/]*\.(pem|key|p12|pfx|ppk|kdbx))$", re.I)
SHAPES = {
    "秘密鍵": rb"-----BEGIN (?:[A-Z0-9]+ ){0,3}PRIVATE KEY(?: BLOCK)?-----",
    "AWS の鍵": rb"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])",
    "Google の鍵": rb"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}(?![A-Za-z0-9_-])",
    "GitHub の鍵": rb"(?<![A-Za-z0-9])(?:gh[pousr]_[0-9A-Za-z]{36}|github_pat_[0-9A-Za-z_]{40})",
    "Hugging Face の鍵": rb"(?<![A-Za-z0-9])hf_[0-9A-Za-z]{30}",
    "RunPod の鍵": rb"(?<![A-Za-z0-9])rpa_[0-9A-Za-z]{30}",
    "sk- で始まる鍵": rb"(?<![A-Za-z0-9])sk-(?:proj-|ant-)?[0-9A-Za-z_-]{32}",
    "Slack の鍵": rb"(?<![A-Za-z0-9])xox[abprs]-[0-9A-Za-z-]{20}",
    "署名付き URL": rb"[?&]X-Amz-Signature=[0-9a-f]{64}",
}
OVERLAP = 512


class Guard:
    """pack_blob の on_block に渡す。かたまりの境目をまたぐ値も見つける。"""

    def __init__(self, names=()):
        self.any = re.compile(b"|".join(b"(?P<k%d>%s)" % (i, p) for i, p in enumerate(SHAPES.values())))
        self.kinds = list(SHAPES)
        self.values = {}
        for name, value in os.environ.items():
            if name in names or (SECRET_NAME.search(name) and len(value) >= 12):
                self.values[name] = value.encode("utf-8", "surrogateescape")
        self.found = {}  # (場所, 種類) → 実際の値か（True なら許可できない）
        self.tail, self.where = b"", None

    def path(self, name):
        if FILE_NAME.search(name):
            self.found[name, "鍵や設定に使う名前のファイル"] = False

    def block(self, name, offset, data):
        if offset == 0 or name != self.where:
            self.tail, self.where = b"", name
        window = self.tail + data
        for hit in self.any.finditer(window):
            self.found.setdefault((name, self.kinds[int(str(hit.lastgroup)[1:])]), False)
        for env, value in self.values.items():
            if value in window:
                self.found[name, f"環境変数 {env} の値"] = True
        keep = max([OVERLAP, *(len(v) for v in self.values.values())])
        self.tail = window[-keep:]

    def problems(self, allowed=()):
        """許可できるのは「形が似ている」だけのもの。環境変数の値そのものは、どの指定でも通さない。"""
        return [f"{name!r}: {kind}" for (name, kind), real in sorted(self.found.items()) if real or name not in allowed]
