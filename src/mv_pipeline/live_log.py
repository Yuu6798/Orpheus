"""外部プログラムの出力を、終わりを待たずにログへ書く。

実行中は、標準出力と標準エラーを届いた順に書く。強制終了やメモリ不足で親ごと止まっても、そこまでの分がファイルに残る。
最後まで読めたら、従来どおりの並び（見出し、標準出力、標準エラー）に書き直す。並びが同じなら書き直さない。
"""
import codecs
import io
import os
from pathlib import Path
from threading import Lock


class LiveLog:
    def __init__(self, path, *, append=False, newline=os.linesep):
        self.path, self.append, self.newline = Path(path), append, newline
        self.error: OSError | None = None
        self._stream = None
        self._start = 0
        self._sources = set()
        self._decoders = {}
        self._lock = Lock()

    def open(self):
        """子を起動できてから開く。起動に失敗したときに、前のログを消さない。書けなければ error に残して実行は続ける。"""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._stream = self.path.open("ab" if self.append else "wb")
            self._start = self._stream.tell()
        except OSError as error:
            self.error = error

    def _write(self, text):
        assert self._stream is not None
        self._stream.write(text.replace("\n", self.newline).encode("utf-8", errors="replace"))
        self._stream.flush()

    def feed(self, source, data, final=False):
        """source（"stdout" / "stderr"）から届いたバイト列。文字や CRLF がかたまりの境で切れてもつなげて読む。"""
        with self._lock:
            if self._stream is None or self.error:
                return
            if source not in self._decoders:
                utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
                self._decoders[source] = io.IncrementalNewlineDecoder(utf8, translate=True)
            text = self._decoders[source].decode(data, final)
            if not text:
                return
            self._sources.add(source)
            try:
                self._write(text)
            except OSError as error:
                self.error = error

    def finish(self, text, *, head=""):
        """閉じる。text は標準出力と標準エラーをつないだ全文、head は前に置く見出し。書けなければ OSError。"""
        with self._lock:
            try:
                if self._stream is not None and not self.error and not head and len(self._sources) < 2:
                    return
                self.error = None
                if self._stream is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    self._stream = self.path.open("ab" if self.append else "wb")
                    self._start = self._stream.tell()
                else:
                    self._stream.truncate(self._start)
                    self._stream.seek(self._start)
                self._write(head + text)
            finally:
                self._close()

    def abandon(self):
        """途中で抜けるとき。届いた分はそのまま残す。"""
        with self._lock:
            self._close()

    def _close(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()
