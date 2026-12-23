"""ワークベンチが命令を 1 つ動かす子プロセス。標準入力の 1 行目が引数で、入力が閉じるか stop が届いたら中止する。"""

import _thread
import json
import os
import threading

from .. import cli, process


def _control():
    """指示の入力を自分だけの番号へ移す。FFmpeg などが、同じ入力を引き継いで stop を読んでしまわないようにする。"""
    source = os.fdopen(os.dup(0), "rb")
    empty = os.open(os.devnull, os.O_RDONLY)
    os.dup2(empty, 0)
    os.close(empty)
    return source


def main():
    source = _control()
    argv = json.loads(source.readline())
    stop, done = threading.Event(), threading.Event()

    def listen():
        source.readline()          # 親が終わったときも、閉じたことが届く
        if not done.is_set():
            # 先に中断を知らせる。外部プログラムを先に止めると、失敗を受けた側が一時ファイルを片付けている最中に中断が届き、片付けが途中で終わる
            _thread.interrupt_main()
            process.cancel(stop)

    threading.Thread(target=listen, name="orpheus-stop", daemon=True).start()
    try:
        with process.cancellable(stop):
            code = cli.main(["--response-json", *argv])
            done.set()
        return code
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
