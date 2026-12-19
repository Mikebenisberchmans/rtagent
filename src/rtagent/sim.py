"""Deterministic simulated environment: scripted speech + scripted screen changes.
The screen is *open-loop* (it doesn't react to agent actions) -- good for benchmarking the
pipeline, not for evaluating model quality."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

import numpy as np

from .types import AudioChunk, Frame
from .util import now

WORD_DUR, WORD_GAP = 0.14, 0.02  # 0.16 s cadence


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Utterance:
    words: tuple[Word, ...]

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end

    @property
    def final_text(self) -> str:
        return " ".join(w.text for w in self.words)


def make_utterance(start: float, segments: list[tuple[str, float]]) -> Utterance:
    """segments = [(text, pause_after_seconds), ...]; a pause > commit_s mid-sentence lets
    the agent commit a partial intent that the user then revises (barge-in)."""
    t, words = start, []
    for text, pause in segments:
        for w in text.split():
            words.append(Word(w, t, t + WORD_DUR))
            t += WORD_DUR + WORD_GAP
        t += pause
    return Utterance(tuple(words))


@dataclass
class Scenario:
    utterances: list[Utterance]
    scene_events: list[tuple[float, str]]  # (t, scene) -- "desktop" | "popup"
    duration: float
    stt_lag: float = 0.08
    final_texts: set[str] = field(init=False)

    def __post_init__(self) -> None:
        self.final_texts = {u.final_text for u in self.utterances}

    def scene_at(self, t: float) -> str:
        scene = "desktop"
        for te, s in self.scene_events:
            if te <= t:
                scene = s
        return scene

    def transcript_at(self, t: float) -> str:
        cur = None
        for u in self.utterances:
            if u.start <= t:
                cur = u
        if cur is None:
            return ""
        return " ".join(w.text for w in cur.words if w.end + self.stt_lag <= t)

    def voiced(self, t0: float, t1: float) -> bool:
        return any(w.start < t1 and w.end > t0 for u in self.utterances for w in u.words)


def default_scenario() -> Scenario:
    flicker = [(8.85, "popup"), (8.92, "desktop"), (8.99, "popup"), (9.06, "desktop")]
    return Scenario(
        utterances=[
            make_utterance(0.7, [("open notepad and type hello", 0.0)]),
            # user pauses mid-sentence, then changes their mind (barge-in):
            make_utterance(3.0, [("open the browser", 0.45), ("actually open the calculator", 0.0)]),
            make_utterance(8.0, [("type good morning", 0.0)]),
        ],
        scene_events=[(5.40, "popup"), (7.0, "desktop"), *flicker],
        duration=11.5,
    )


class SimScreen:
    def __init__(self, scenario: Scenario, seed: int = 7) -> None:
        self.sc = scenario
        self.t0 = now()
        self._ids = count()
        rng = np.random.default_rng(seed)
        base = (rng.integers(0, 8, (8, 8)) * 28 + 20).astype(np.float32)
        self._base = np.kron(base, np.ones((8, 8), dtype=np.float32))

    def start(self, t0: float) -> None:
        self.t0 = t0

    async def grab(self) -> Frame:
        ts = now()
        rel = ts - self.t0
        scene = self.sc.scene_at(rel)
        fid = next(self._ids)
        img = self._base.copy()
        if scene == "popup":
            img[20:44, 18:46] = 235.0
            img[28:36, 26:38] = 30.0
        if int(rel) % 2 == 0:  # ticking clock: changes a single grid cell
            img[0:4, 60:64] += 45.0
        img += np.asarray(np.random.default_rng(fid).normal(0, 1.5, img.shape), dtype=np.float32)
        return Frame(
            fid, ts, np.asarray(np.clip(img, 0, 255), dtype=np.float32), (1920, 1080), {"scene": scene}
        )


class SimAudio:
    SR = 16000

    def __init__(self, scenario: Scenario, chunk_s: float = 0.03) -> None:
        self.sc, self.chunk_s = scenario, chunk_s
        self.t0 = now()
        self._k = 0

    def start(self, t0: float) -> None:
        self.t0 = t0
        self._k = 0

    async def poll(self) -> list[AudioChunk]:
        out: list[AudioChunk] = []
        rel = now() - self.t0
        while (self._k + 1) * self.chunk_s <= rel:
            a, b = self._k * self.chunk_s, (self._k + 1) * self.chunk_s
            rng = np.random.default_rng(self._k)
            amp = 3000.0 if self.sc.voiced(a, b) else 40.0
            pcm = (rng.normal(0, amp, int(self.SR * self.chunk_s))).astype(np.int16)
            out.append(AudioChunk(self.t0 + b, pcm, {"transcript": self.sc.transcript_at(b)}))
            self._k += 1
        return out
