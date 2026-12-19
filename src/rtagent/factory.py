from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .audio import STT, HttpWhisperSTT, MicAudio, MockSTT
from .capture import MssScreen
from .config import Config
from .executors import Executor, make_executor
from .models import ModelClient, make_model
from .sim import Scenario, SimAudio, SimScreen, default_scenario
from .types import AudioChunk, Frame
from .util import now


class Screen(Protocol):
    def start(self, t0: float) -> None: ...
    async def grab(self) -> Frame: ...


class Audio(Protocol):
    def start(self, t0: float) -> None: ...
    async def poll(self) -> list[AudioChunk]: ...


@dataclass
class Env:
    screen: Screen
    audio: Audio
    stt: STT
    model: ModelClient
    executor: Executor
    scenario: Scenario | None = None
    t0: float = 0.0

    def start(self) -> None:
        self.t0 = now()
        self.screen.start(self.t0)
        self.audio.start(self.t0)

    async def close(self) -> None:
        await self.model.aclose()


def build_env(cfg: Config, scenario: Scenario | None = None) -> Env:
    stt: Any
    if cfg.source == "sim":
        sc = scenario or default_scenario()
        screen: Screen = SimScreen(sc)
        audio: Audio = SimAudio(sc, cfg.chunk_s)
    else:
        sc = None
        screen, audio = MssScreen(), MicAudio(cfg.chunk_s)
    if cfg.stt == "whisper":
        stt = HttpWhisperSTT(cfg.stt_base_url, cfg.stt_api_key, cfg.stt_model)
    else:
        stt = MockSTT()
    return Env(screen, audio, stt, make_model(cfg), make_executor(cfg), sc)
