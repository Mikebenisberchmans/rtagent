from __future__ import annotations

import numpy as np

from .metrics import Telemetry
from .types import Frame, Thumb

THUMB = 64
GRID = 16
CELL_DELTA = 12.0  # luminance delta (0..255) for a grid cell to count as changed


def pool_gray(arr: np.ndarray, size: int = THUMB) -> Thumb:
    """BGRA/BGR screen array -> size x size grayscale float32. Strided pre-sample keeps this
    ~ms even at 4K."""
    h, w = arr.shape[:2]
    sy, sx = max(1, h // (size * 4)), max(1, w // (size * 4))
    sub = arr[::sy, ::sx, :3].astype(np.float32)
    h2, w2 = sub.shape[0] // size * size, sub.shape[1] // size * size
    sub = sub[:h2, :w2]
    blocks = sub.reshape(size, h2 // size, size, w2 // size, 3).mean(axis=(1, 3))
    weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)  # BGR
    return (blocks @ weights).astype(np.float32)


def cell_grid(t: Thumb) -> Thumb:
    k = THUMB // GRID
    return t.reshape(GRID, k, GRID, k).mean(axis=(1, 3)).astype(np.float32)


def change_fraction(a: Thumb, b: Thumb) -> float:
    """Fraction of the 16x16 grid whose mean luminance moved more than CELL_DELTA.
    Robust to sensor noise / blinking cursors (1 cell = 0.4%), sensitive to windows & popups."""
    return float((np.abs(cell_grid(a) - cell_grid(b)) > CELL_DELTA).mean())


def region_change(a: Thumb, b: Thumb, box: tuple[float, float, float, float]) -> float:
    """Same as change_fraction but restricted to a normalised (x0,y0,x1,y1) box."""
    x0, y0, x1, y1 = box
    c0, c1 = max(0, int(x0 * GRID)), min(GRID, int(np.ceil(x1 * GRID)))
    r0, r1 = max(0, int(y0 * GRID)), min(GRID, int(np.ceil(y1 * GRID)))
    if c1 <= c0 or r1 <= r0:
        return 0.0
    d = np.abs(cell_grid(a) - cell_grid(b))[r0:r1, c0:c1] > CELL_DELTA
    return float(d.mean())


class FrameSlot:
    """Size-1 overwrite slot. The producer never blocks; a slow consumer always sees the
    newest frame. Overwriting an unconsumed frame is counted as a backpressure drop."""

    def __init__(self, tel: Telemetry) -> None:
        self.tel = tel
        self.latest: Frame | None = None
        self._unconsumed = False
        self._oldest_ts: float | None = None

    def put(self, frame: Frame, *, new: bool = True) -> None:
        if new:
            if self._unconsumed:
                self.tel.inc("frames_overwritten")
            else:
                self._oldest_ts = frame.ts
            self._unconsumed = True
        self.latest = frame

    def consume(self) -> tuple[Frame | None, float | None]:
        """Returns (newest frame, ts of the OLDEST unconsumed change) and marks consumed."""
        oldest = self._oldest_ts if self._unconsumed else None
        self._unconsumed = False
        self._oldest_ts = None
        return self.latest, oldest
