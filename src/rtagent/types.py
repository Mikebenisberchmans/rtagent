from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

Thumb = npt.NDArray[np.float32]  # 64x64 grayscale thumbnail, 0..255


@dataclass(slots=True)
class Frame:
    frame_id: int  # monotonic, assigned by the screen source
    ts: float  # time.monotonic() at capture
    thumb: Thumb
    screen_size: tuple[int, int] = (1920, 1080)
    meta: dict[str, Any] = field(default_factory=dict)
    encoder: Callable[[], Awaitable[bytes]] | None = None  # lazy JPEG encode (live mode)

    async def encode(self) -> bytes:
        if self.encoder is None:
            raise RuntimeError("frame has no encoder (sim frames are text-only)")
        return await self.encoder()


@dataclass(slots=True)
class AudioChunk:
    ts: float  # monotonic time at the END of the chunk
    pcm: npt.NDArray[np.int16]
    meta: dict[str, Any] = field(default_factory=dict)  # sim only: ground-truth transcript


@dataclass(slots=True)
class Intent:
    text: str = ""
    version: int = 0  # bumped on every committed change of the user's instruction
    ts: float = 0.0  # when this version was committed
    speech_end_ts: float = 0.0  # last voiced audio before commit (latency anchor)

    def snapshot(self) -> Intent:
        return Intent(self.text, self.version, self.ts, self.speech_end_ts)


@dataclass(slots=True)
class Command:
    action: dict[str, Any]
    frame_id: int
    intent_version: int
    batch_id: int
    seq: int
    trigger_ts: float  # earliest stimulus (speech end / first changed frame) behind this call
    created_ts: float  # when the command finished streaming
    intent_text: str
    thumb: Thumb  # frame this command was planned from (for drift checks)
    frame_scene: str | None = None
