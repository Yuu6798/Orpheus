"""Independent pieces of work side by side on the cores of this computer. Results come in the order of the list, and
they are those of one after the other, bit for bit.

    together(draw, views)     in threads: NumPy lets others go on while it counts through a large array
    pieces(kind, locks, ...)  the same for pieces of a block. A ledger gives those back that it still has
    away(solve, *arrays)      in a process of its own: for a loop over many small arrays, called from such a thread
    beside(work, *words)      other processes that go through the same list, and `held(path)` so that each piece of it
                              is done by one of them

DAEDALUS_CORES says how many pieces run at once, 4 if it is not set. With 1 everything runs one after the other.
"""

import os
import pickle
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from importlib import import_module
from pathlib import Path

CORES = max(1, int(os.environ.get("DAEDALUS_CORES") or min(4, os.cpu_count() or 1)))
_pool, _lock = None, threading.Lock()
_book: ContextVar = ContextVar("book", default=None)


def _hands():
    global _pool
    with _lock:
        _pool = _pool or ThreadPoolExecutor(CORES - 1, "crew")
    return _pool


def together(do, items):
    """[do(item) for item in items], several at once. Whoever waits takes over what nobody has begun, so `do` may call
    `together` again."""
    items = list(items)
    if CORES < 2 or len(items) < 2:
        return [do(item) for item in items]

    def one(item):
        try:
            return do(item), None
        except BaseException as error:  # the first in the list is raised, as it would be one after the other
            return None, error

    waiting = [_hands().submit(copy_context().run, one, item) for item in items[1:]]
    done = {0: one(items[0])}
    for i in range(len(waiting), 0, -1):
        if waiting[i - 1].cancel():
            done[i] = one(items[i])
    out = [done[i] if i in done else waiting[i - 1].result() for i in range(len(items))]
    for _, error in out:
        if error is not None:
            raise error
    return [value for value, _ in out]


def pieces(kind, items, inputs, make):
    """[make(item) for item in items], several at once, each of them plain values or arrays. inputs(item) gives all that
    make(item) reads: while a block with a ledger is made, a piece is taken from there if that is as before."""
    book = _book.get()
    return together(make, items) if book is None else book(kind, items, inputs, make)


@contextmanager
def keeping(book):
    """Within this, `pieces` asks book(kind, items, inputs, make)."""
    before = _book.set(book)
    try:
        yield
    finally:
        _book.reset(before)


def away(do, *args):
    """do(*args) for a function at the top of a module of Daedalus. What cannot be sent is done here."""
    if CORES > 1:
        try:
            job = pickle.dumps((do, args), pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, AttributeError, TypeError):
            return do(*args)
        done = subprocess.run(**_process("_serve"), input=job, capture_output=True, check=False)
        if done.returncode == 0:
            return pickle.loads(done.stdout)
    return do(*args)  # where it fails it fails here, with its own message


def beside(work, *words):
    """Start `work`, a name like "blocks:ahead", with these words in processes for all other cores. Nobody waits for
    them and nothing depends on them: what they get done in time is found in the ledger."""
    quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [subprocess.Popen(**_process("_work", work, *words), **quiet) for _ in range(CORES - 1)]


@contextmanager
def held(path):
    """Whether this process is the one that holds the file. When it ends, however it ends, the file is free again."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as file:
        try:
            if os.name == "nt":
                import msvcrt

                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            if os.name == "nt":
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def _process(entry, *words):
    path = os.pathsep.join([str(Path(__file__).parents[1]), *filter(None, [os.environ.get("PYTHONPATH")])])
    return dict(
        args=[sys.executable, "-c", f"from daedalus.crew import {entry}; {entry}()", *map(str, words)],
        env=dict(os.environ, PYTHONPATH=path, DAEDALUS_CORES="1"),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _work():
    module, _, name = sys.argv[1].partition(":")
    getattr(import_module(f"daedalus.{module}"), name)(*sys.argv[2:])


def _serve():
    do, args = pickle.load(sys.stdin.buffer)
    out = sys.stdout.buffer
    sys.stdout = sys.stderr  # nothing that is printed gets among the bytes
    out.write(pickle.dumps(do(*args), pickle.HIGHEST_PROTOCOL))
    out.flush()
