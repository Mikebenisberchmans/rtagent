from __future__ import annotations

import asyncio
import io
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from typing import Any

from .types import Frame
from .util import now
from .vision import pool_gray


class MssScreen:
    """Live capture. mss keeps thread-local GDI handles on Windows, so every grab runs on ONE
    dedicated thread that also owns the mss instance."""

    def __init__(self, monitor: int = 1, max_side: int = 1024, jpeg_quality: int = 70) -> None:
        self.monitor, self.max_side, self.q = monitor, max_side, jpeg_quality
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mss")
        self._sct: Any = None
        self._ids = count()

    def start(self, t0: float) -> None:
        pass

    def _grab_sync(self) -> tuple[Any, float]:
        import mss

        if self._sct is None:
            self._sct = mss.mss()
        shot = self._sct.grab(self._sct.monitors[self.monitor])
        return shot, now()

    async def grab(self) -> Frame:
        import numpy as np

        loop = asyncio.get_running_loop()
        shot, ts = await loop.run_in_executor(self._pool, self._grab_sync)
        arr = np.asarray(shot)  # BGRA view, no copy
        thumb = pool_gray(arr)
        size = (shot.width, shot.height)
        rgb = shot.rgb  # bytes; conversion cost paid once per frame...

        async def encode() -> bytes:  # ...but JPEG encoding only for frames sent to the model
            def _enc() -> bytes:
                from PIL import Image

                img = Image.frombytes("RGB", size, rgb)
                img.thumbnail((self.max_side, self.max_side))
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=self.q)
                return buf.getvalue()

            return await loop.run_in_executor(None, _enc)

        return Frame(next(self._ids), ts, thumb, size, {}, encode)
