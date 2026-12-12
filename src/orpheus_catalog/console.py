"""Standard output for the catalog and MV entry points in the same distribution."""
import errno
import os
import stat
import sys


def configure_output():
    """Use UTF-8 for redirected CLI output, leaving terminals and supplied streams alone."""
    for stream, original in ((sys.stdout, sys.__stdout__), (sys.stderr, sys.__stderr__)):
        if stream is original and hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def _closed_pipe(error, fd):
    if isinstance(error, BrokenPipeError):
        return True
    # Windows can report a disconnected pipe as EINVAL. Keep that error
    # visible for regular files, terminals and streams without a descriptor.
    if sys.platform != "win32" or error.errno != errno.EINVAL or fd is None:
        return False
    try:
        return stat.S_ISFIFO(os.fstat(fd).st_mode)
    except OSError:
        return False


def write_stdout(text, *, end="\n"):
    """Return False if the reader has closed the pipe. Preserve other write errors."""
    try:
        print(text, end=end, flush=True)
    except OSError as error:
        # A failed flush can leave bytes in TextIOWrapper's buffer. Redirect the
        # already-lost output before interpreter shutdown retries that flush
        # (which would otherwise replace exit 1 with exit 120).
        try:
            fd = sys.stdout.fileno()
        except (AttributeError, OSError, ValueError):
            fd = None
        if not _closed_pipe(error, fd):
            raise
        if fd is not None and sys.stdout is sys.__stdout__:
            sink = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(sink, fd)
            finally:
                os.close(sink)
        return False
    return True
