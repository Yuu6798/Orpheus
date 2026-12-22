"""制作画面から開くワークベンチ。同じプロセスの別の流れで動かし、窓を閉じるときに一緒に終える。"""

import threading
import webbrowser


class Bench:
    def __init__(self, notify):
        self.notify = notify          # 画面の流れへ渡す受け皿。ここからは Tk に触れない
        self.thread = self.server = None

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def open(self, folder):
        """開くか、もう開いているページをもう一度出す。"""
        if self.running:
            if self.server:
                webbrowser.open(self.server.url)
            return
        self.thread = threading.Thread(target=self._serve, args=(folder,), name="orpheus-workbench", daemon=True)
        self.thread.start()

    def _serve(self, folder):
        from .start import explain
        from .workbench.server import serve

        def ready(server):
            self.server = server
            self.notify("opened", str(folder))
            webbrowser.open(server.url)

        try:
            folder.mkdir(parents=True, exist_ok=True)
            serve([folder], ready=ready)
        except Exception as exc:  # noqa: BLE001 - 理由は画面で見せる
            self.notify("failed", explain(exc))
        else:
            self.notify("closed", None)
        finally:
            self.server = None

    def close(self, seconds=15):
        """動かしている処理も止める。"""
        if self.running and self.server:
            self.server.shutdown()
        if self.thread:
            self.thread.join(seconds)
