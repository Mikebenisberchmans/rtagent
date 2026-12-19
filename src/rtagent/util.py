from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Iterator


def now() -> float:
    return time.monotonic()


@contextlib.contextmanager
def timer_resolution(ms: int = 1) -> Iterator[None]:
    """Windows' default timer tick is ~15.6 ms, which wrecks asyncio.sleep() precision.
    Ask for 1 ms for the duration of the run. No-op elsewhere."""
    if sys.platform != "win32":
        yield
        return
    import ctypes

    winmm = ctypes.windll.winmm  # type: ignore[attr-defined,unused-ignore]
    winmm.timeBeginPeriod(ms)
    try:
        yield
    finally:
        winmm.timeEndPeriod(ms)
