from __future__ import annotations

import asyncio
import io
import math
import wave
from collections import deque
from typing import Any, Protocol

import httpx
import numpy as np

from .config import Config
from .metrics import Telemetry
from .types import AudioChunk, Intent
from .util import now

SR = 16000


class EnergyVAD:
    """Dependency-free energy VAD with hangover. `active` stays True for `hangover_s` after the
    last voiced chunk so inter-word gaps don't flap. Swap for webrtcvad/silero if you like."""

    def __init__(self, rms_threshold: float, hangover_s: float) -> None:
        self.thr, self.hang = rms_threshold, hangover_s
        self.last_voiced_ts = -math.inf

    def update(self, chunk: AudioChunk) -> tuple[bool, bool]:
        rms = float(np.sqrt(np.mean(chunk.pcm.astype(np.float32) ** 2)))
        voiced = rms >= self.thr
        if voiced:
            self.last_voiced_ts = chunk.ts
        return voiced, (chunk.ts - self.last_voiced_ts) <= self.hang


class STT(Protocol):
    async def reset(self) -> None: ...
    async def push(self, chunk: AudioChunk) -> str | None: ...
    async def flush(self) -> None: ...


class MockSTT:
    """Deterministic 'streaming STT': returns the ground-truth cumulative partial transcript
    the simulator attached to each chunk."""

    async def reset(self) -> None:
        pass

    async def push(self, chunk: AudioChunk) -> str | None:
        t = chunk.meta.get("transcript")
        return t if isinstance(t, str) else None

    async def flush(self) -> None:
        pass


class HttpWhisperSTT:
    """Pseudo-streaming STT over an OpenAI-compatible /audio/transcriptions endpoint (e.g.
    Groq Whisper): re-transcribes the growing utterance buffer every `partial_interval_s`
    in a background task, so push() never blocks the listen loop."""

    def __init__(self, base_url: str, api_key: str, model: str, partial_interval_s: float = 0.6):
        try:
            import h2  # noqa: F401

            http2 = True
        except ImportError:
            http2 = False
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            http2=http2,
            timeout=httpx.Timeout(10.0, connect=5.0),
        )
        self.model, self.interval = model, partial_interval_s
        self._buf: list[Any] = []
        self._text: str | None = None
        self._task: asyncio.Task[None] | None = None
        self._last_req = -math.inf
        self._gen = 0

    async def reset(self) -> None:
        self._gen += 1
        self._buf.clear()
        self._text = ""

    async def push(self, chunk: AudioChunk) -> str | None:
        self._buf.append(chunk.pcm)
        idle = self._task is None or self._task.done()
        if idle and chunk.ts - self._last_req >= self.interval:
            self._request()
        return self._text

    async def flush(self) -> None:  # end of speech: make sure the tail gets transcribed
        if self._buf and (self._task is None or self._task.done()):
            self._request()

    def _request(self) -> None:
        self._last_req = now()
        self._task = asyncio.create_task(self._send(np.concatenate(self._buf), self._gen))

    async def _send(self, pcm: Any, gen: int) -> None:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())
        try:
            r = await self._client.post(
                "/audio/transcriptions",
                files={"file": ("u.wav", buf.getvalue(), "audio/wav")},
                data={"model": self.model, "response_format": "json", "temperature": "0"},
            )
            r.raise_for_status()
            if gen == self._gen:
                self._text = str(r.json().get("text", "")).strip()
        except Exception:  # keep the pipeline alive; next partial will retry
            pass


class MicAudio:
    """Live microphone via sounddevice. The PortAudio callback runs on its own thread and
    appends to a deque (thread-safe); poll() drains it from the event loop."""

    def __init__(self, chunk_s: float = 0.03) -> None:
        self.chunk_s = chunk_s
        self._q: deque[AudioChunk] = deque(maxlen=2000)
        self._stream: Any = None

    def start(self, t0: float) -> None:
        import sounddevice as sd

        def cb(indata: Any, frames: int, t: Any, status: Any) -> None:
            self._q.append(AudioChunk(now(), indata[:, 0].copy()))

        self._stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="int16", blocksize=int(SR * self.chunk_s), callback=cb
        )
        self._stream.start()

    async def poll(self) -> list[AudioChunk]:
        out: list[AudioChunk] = []
        while self._q:
            out.append(self._q.popleft())
        return out


class IntentTracker:
    """VAD + streaming STT -> versioned Intent. Pure chunk-driven (uses chunk timestamps), so
    the concurrent agent (feeds chunks live) and the sequential baseline (feeds a batch per
    loop iteration) share exactly the same logic.

    * A new utterance starts after `utt_gap_s` of silence -> STT buffer reset.
    * A transcript that is stable for `commit_s` is committed: intent.version += 1.
    * If the transcript changes after a commit (user keeps talking / corrects themselves) the
      intent is invalidated immediately (version += 1, text == "") and re-committed once the
      new transcript is stable (version += 1). Consumers compare versions to detect barge-in.
    * `vad_gate=True`: silence never reaches the (paid) STT. The baseline streams everything.
    """

    def __init__(self, stt: STT, cfg: Config, tel: Telemetry, *, vad_gate: bool) -> None:
        self.stt, self.cfg, self.tel, self.vad_gate = stt, cfg, tel, vad_gate
        self.vad = EnergyVAD(cfg.vad_rms, cfg.vad_hangover_s)
        self.intent = Intent()
        self._partial = ""
        self._partial_ts = 0.0
        self._was_active = False

    async def feed(self, chunk: AudioChunk) -> bool:
        """Process one chunk. Returns True if the intent was (re)committed."""
        self.tel.inc("stt_chunks_total")
        prev_voiced = self.vad.last_voiced_ts
        voiced, active = self.vad.update(chunk)
        if voiced and chunk.ts - prev_voiced >= self.cfg.utt_gap_s:
            await self.stt.reset()
            self._partial = ""
        if self._was_active and not active:
            await self.stt.flush()
        self._was_active = active
        invalidated = False
        if not self.vad_gate or active:
            self.tel.inc("stt_chunks_sent")
            text = await self.stt.push(chunk)
            if text is not None and text != self._partial:
                self._partial, self._partial_ts = text, chunk.ts
                if self.intent.text and text and text != self.intent.text:
                    # BARGE-IN: the user is still talking / changed their mind after we
                    # committed. Invalidate at once (version bump, text cleared) so the agent
                    # cancels in-flight inference and queued commands go stale immediately,
                    # without waiting for the new sentence to finish.
                    self.intent.text = ""
                    self.intent.version += 1
                    self.intent.ts = chunk.ts
                    invalidated = True
        if (
            self._partial
            and self._partial != self.intent.text
            and chunk.ts - self._partial_ts >= self.cfg.commit_s
        ):
            self.intent.text = self._partial
            self.intent.version += 1
            self.intent.ts = chunk.ts
            self.intent.speech_end_ts = self.vad.last_voiced_ts
            return True
        return invalidated

    @property
    def pending(self) -> bool:
        """User has said something that is not (yet) committed as the current intent."""
        return bool(self._partial) and self._partial != self.intent.text
