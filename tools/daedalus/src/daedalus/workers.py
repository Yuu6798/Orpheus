"""Spawn workers only after limiting numerical runtimes. Never split a job based on pool size."""

import ctypes
import multiprocessing
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
_ENVIRONMENT = threading.RLock()


@contextmanager
def single_thread(*, spawning=False):
    # Spawn inherits the environment *before* importing the interpreter entry point.
    # Setting these in the initializer would be too late for numpy and numba.
    with _ENVIRONMENT:
        before = {k: os.environ.get(k) for k in VARIABLES}
        # An embedding application can have launched Numba already. Its pool
        # size is then immutable, but its active thread mask is reversible.
        numba = None if spawning else sys.modules.get("numba")
        old_threads = numba.get_num_threads() if numba is not None else None
        try:
            if numba is not None:
                numba.set_num_threads(1)
            for key in VARIABLES:
                if key != "NUMBA_NUM_THREADS" or numba is None:
                    os.environ[key] = "1"
            yield
        finally:
            if numba is not None:
                numba.set_num_threads(old_threads)
            for k, value in before.items():
                if value is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = value


def available_memory():
    try:
        if sys.platform == "win32":

            class Status(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    *((k, ctypes.c_uint64) for k in ("total", "free", "pt", "pf", "vt", "vf", "ext")),
                ]

            status = Status()
            status.length = ctypes.sizeof(Status)
            return int(status.free) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
        with open("/proc/meminfo", encoding="ascii") as stream:
            return next(int(line.split()[1]) * 1024 for line in stream if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError, AttributeError):
        return None


def worker_count(jobs, tasks, worker_bytes):
    if type(jobs) is not int or jobs < 1:
        raise ValueError("--jobs must be a positive integer")
    if jobs == 1 or tasks <= 1:
        return 1
    free = available_memory()
    fits = 1 if free is None else free * 3 // (5 * worker_bytes)
    # The parent project's parity tests also run on Python 3.11 and 3.12.
    cpu_count = getattr(os, "process_cpu_count", os.cpu_count)
    return max(1, min(jobs, tasks, fits, cpu_count() or 1, 61 if sys.platform == "win32" else jobs))


def mapped(directory, arrays):
    """NPZ members cannot be memory-mapped. Serialize each dense array once, outside the output."""
    import numpy as np

    paths = {}
    for i, (key, array) in enumerate(arrays.items()):
        path = Path(directory) / f"{i}.npy"
        np.save(path, array, allow_pickle=False)
        paths[key] = path
    return paths


def reopen(paths):
    import numpy as np

    return {key: np.load(path, mmap_mode="r", allow_pickle=False) for key, path in paths.items()}


@contextmanager
def pool(count, start, *args):
    with (
        single_thread(spawning=True),
        ProcessPoolExecutor(
            max_workers=count, mp_context=multiprocessing.get_context("spawn"), initializer=start, initargs=args
        ) as executor,
    ):
        yield executor
