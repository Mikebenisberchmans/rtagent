from __future__ import annotations

import asyncio
import logging
from typing import Any, Protocol

from .config import Config

log = logging.getLogger("rtagent.exec")


class Executor(Protocol):
    async def run(self, action: dict[str, Any]) -> None: ...


class DryRunExecutor:
    def __init__(self, cost_s: float = 0.005) -> None:
        self.cost_s = cost_s
        self.log: list[dict[str, Any]] = []

    async def run(self, action: dict[str, Any]) -> None:
        await asyncio.sleep(self.cost_s)
        self.log.append(action)
        log.info("DRY-RUN %s", action)


class PyAutoGUIExecutor:
    """Real input injection (Windows: SendInput under the hood). Move the mouse to a screen
    corner to trigger pyautogui's fail-safe abort."""

    def __init__(self) -> None:
        import pyautogui

        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = True
        self.pg = pyautogui

    def _do(self, a: dict[str, Any]) -> None:
        w, h = self.pg.size()
        t = a.get("type")
        if t == "click":
            self.pg.click(int(a["x"]) / 1000 * w, int(a["y"]) / 1000 * h)
        elif t == "type":
            self.pg.write(str(a["text"]), interval=0.005)
        elif t == "key":
            keys = str(a["key"]).lower().split("+")
            self.pg.hotkey(*keys) if len(keys) > 1 else self.pg.press(keys[0])
        elif t == "scroll":
            self.pg.scroll(int(a.get("dy", 0)))

    async def run(self, action: dict[str, Any]) -> None:
        if action.get("type") == "wait":
            await asyncio.sleep(int(action.get("ms", 0)) / 1000)
        else:
            await asyncio.to_thread(self._do, action)


def make_executor(cfg: Config) -> Executor:
    return PyAutoGUIExecutor() if cfg.executor == "pyautogui" else DryRunExecutor(cfg.exec_cost_s)
