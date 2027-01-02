"""Optional Numba JIT and ModernGL dynamic loader helpers for `aether.storm`.

Allows `aether.storm` to run both with `--extra fast` (Numba JIT acceleration) and in pure
base dependencies (`numpy`, `scipy`, `Pillow`), while keeping static type checking (`ty`) clean
without requiring `moderngl` in headless CI environments.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

_F = TypeVar("_F", bound=Callable[..., Any])

if TYPE_CHECKING:
    from builtins import range as prange

    def njit(*args: Any, **kwargs: Any) -> Callable[[_F], _F]: ...
else:
    try:
        from numba import njit, prange
    except ImportError:
        prange = range

        def njit(*args: Any, **kwargs: Any) -> Callable[[_F], _F]:
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]

            def _wrap(fn: _F) -> _F:
                return fn

            return _wrap


def try_moderngl() -> Any | None:
    """Dynamically import `moderngl` when installed, returning `None` on headless CPU environments."""
    try:
        return importlib.import_module("moderngl")
    except ImportError:
        return None
