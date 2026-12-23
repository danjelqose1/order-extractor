"""Coordinate access to MuPDF's process-wide native store."""
import threading
from contextlib import contextmanager

_lock = threading.RLock()


@contextmanager
def pdf_operation():
    # Never hold this across a network request. Document handles must close
    # before another thread renders or clears the native image cache.
    import fitz

    with _lock:
        try:
            yield
        finally:
            fitz.TOOLS.store_shrink(100)
