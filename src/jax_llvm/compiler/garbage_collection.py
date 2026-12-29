"""Prevents Python from searching for reference cycles again and again while many objects are created."""

from __future__ import annotations

import gc
import threading
from collections.abc import Iterator
from contextlib import contextmanager

_lock = threading.Lock()
_pause_count = 0  # how many threads are executing code for which the search is paused
_was_enabled = False  # before the first of them began


@contextmanager
def paused_garbage_collection() -> Iterator[None]:
    """Python does not search for unused reference cycles during the enclosed code; everything else is released at once.

    Such a search begins whenever a certain number of objects has been created, and from time to time it visits all
    objects of the process.  This is in vain while a program is compiled, because nearly all of them are still needed.
    """
    global _pause_count, _was_enabled
    with _lock:
        if _pause_count == 0:
            _was_enabled = gc.isenabled()
            gc.disable()
        _pause_count += 1
    try:
        yield
    finally:
        with _lock:
            _pause_count -= 1
            if _pause_count == 0 and _was_enabled:
                gc.enable()
