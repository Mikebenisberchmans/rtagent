"""Traditional baseline: capture -> send -> wait for FULL response -> execute all -> repeat.
Same model, same prompt builder, same intent tracker; no frame diffing, no VAD gating, no
staleness/drift checks, one call per loop turn."""

from __future__ import annotations

import contextlib
from itertools import count

from .audio import IntentTracker
from .config import Config
from .factory import Env
from .metrics import CallRecord, Telemetry
from .models import ProgressLog, StreamingJSONParser, build_prompt
from .types import Command
from .util import now
from .vision import change_fraction


class SequentialAgent:
    def __init__(self, env: Env, cfg: Config, tel: Telemetry) -> None:
        self.env, self.cfg, self.tel = env, cfg, tel
        self.tracker = IntentTracker(env.stt, cfg, tel, vad_gate=False)  # streams all audio
        self.progress = ProgressLog()
        self._batch_ids = count(1)

    async def run(self, duration: float | None = None) -> None:
        await self.env.model.warmup()
        self.env.start()
        end = now() + duration if duration else float("inf")
        last_version, last_thumb = 0, None
        try:
            while now() < end:
                # 1. capture (one frame per turn; everything in between is never seen)
                frame = await self.env.screen.grab()
                self.tel.inc("frames_captured")
                # 2. read whatever audio accumulated while we were busy
                for chunk in await self.env.audio.poll():
                    await self.tracker.feed(chunk)
                intent = self.tracker.intent.snapshot()
                intent_changed = intent.version != last_version and bool(intent.text)
                frame_changed = (
                    last_thumb is not None and change_fraction(last_thumb, frame.thumb) >= self.cfg.min_change
                )
                stimuli = []
                if intent_changed:
                    stimuli.append(intent.speech_end_ts)
                if frame_changed:
                    stimuli.append(frame.ts)  # understates latency: the real change was earlier
                idle = not stimuli  # accounting only -- the baseline calls the API regardless
                trigger_ts = min(stimuli) if stimuli else now()
                last_version, last_thumb = intent.version, frame.thumb
                # 3. send + wait for the complete response
                call = CallRecord(start=now(), idle=idle)
                self.tel.calls.append(call)
                parser = StreamingJSONParser()
                actions: list[dict[str, object]] = []
                prompt = build_prompt(intent.text, frame, self.progress.get(intent.version))
                try:
                    async for piece in self.env.model.stream(prompt):
                        actions.extend(parser.feed(piece))
                except Exception:
                    self.tel.inc("infer_errors")
                call.end = now()
                # 4. execute every action blindly, in order
                batch = next(self._batch_ids)
                for seq, a in enumerate(actions):
                    cmd = Command(
                        dict(a),
                        frame.frame_id,
                        intent.version,
                        batch,
                        seq,
                        trigger_ts,
                        now(),
                        intent.text,
                        frame.thumb,
                        frame.meta.get("scene"),
                    )
                    if a.get("type") == "noop":
                        self.tel.record(cmd, "noop", now())
                        continue
                    await self.env.executor.run(cmd.action)
                    self.tel.record(cmd, "executed", now())
                    self.progress.add(intent.version, cmd.action)
        finally:
            with contextlib.suppress(Exception):
                await self.env.close()
