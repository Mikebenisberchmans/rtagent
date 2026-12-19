"""Decoupled 4-loop pipeline: observe() / listen() / infer() / execute() under asyncio.gather()."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from itertools import count

from .audio import IntentTracker
from .config import Config
from .factory import Env
from .metrics import CallRecord, Telemetry
from .models import ProgressLog, StreamingJSONParser, build_prompt
from .types import Command, Frame, Intent, Thumb
from .util import now
from .vision import FrameSlot, change_fraction, region_change

log = logging.getLogger("rtagent.concurrent")


class ConcurrentAgent:
    def __init__(self, env: Env, cfg: Config, tel: Telemetry) -> None:
        self.env, self.cfg, self.tel = env, cfg, tel
        self.tracker = IntentTracker(env.stt, cfg, tel, vad_gate=True)
        self.intent: Intent = self.tracker.intent  # shared, mutable, versioned
        self.slot = FrameSlot(tel)  # size-1 overwrite slot == `latest_frame`
        self.wake = asyncio.Event()  # "something may have changed" doorbell
        self.queue: asyncio.Queue[Command] = asyncio.Queue(maxsize=cfg.queue_size)
        self.progress = ProgressLog()
        self._batch_ids = count(1)
        self._last_version = 0  # intent version of the last inference
        self._last_thumb: Thumb | None = None  # frame thumbnail of the last inference
        self._ref: tuple[int, Frame] | None = None  # (batch_id, frame) drift reference

    # ------------------------------------------------------------------ observe
    async def observe(self) -> None:
        """Capture at cfg.fps. Unchanged frames are dropped here (never reach the model).
        Changed frames overwrite the size-1 slot, so slow inference can't build a backlog."""
        period = 1.0 / self.cfg.fps
        ref = None
        next_t = now()
        while True:
            frame = await self.env.screen.grab()
            self.tel.inc("frames_captured")
            if ref is None:
                ref = frame.thumb
                self.slot.put(frame, new=False)  # prime: available, but not a trigger
            elif change_fraction(ref, frame.thumb) >= self.cfg.min_change:
                ref = frame.thumb
                self.slot.put(frame)
                self.wake.set()
            else:
                self.tel.inc("frames_dropped_unchanged")
            next_t += period
            delay = next_t - now()
            if delay > 0:
                await asyncio.sleep(delay)
            else:
                next_t = now()  # fell behind: don't burst-catch-up
                await asyncio.sleep(0)

    # ------------------------------------------------------------------ listen
    async def listen(self) -> None:
        """Mic/sim chunks -> VAD -> streaming STT -> Intent(version). A committed change bumps
        intent.version; infer() sees that on wake and cancels the in-flight call."""
        while True:
            for chunk in await self.env.audio.poll():
                if await self.tracker.feed(chunk):
                    log.debug("intent v%d: %r", self.intent.version, self.intent.text)
                    self.wake.set()
            await asyncio.sleep(self.cfg.chunk_s)

    # ------------------------------------------------------------------ infer
    async def infer(self) -> None:
        task: asyncio.Task[None] | None = None
        try:
            while True:
                await self.wake.wait()
                self.wake.clear()
                busy = task is not None and not task.done()
                intent_changed = self.intent.version != self._last_version
                if intent_changed and not self.intent.text:
                    # barge-in invalidation: kill in-flight inference now; the replacement call
                    # starts when the new transcript commits.
                    if busy and task is not None:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        self.tel.inc("barge_in_cancels")
                    self._last_version = self.intent.version
                    continue
                if busy and not intent_changed:
                    continue  # frame-only change: coalesce, in-flight call finishes first
                if self.tracker.pending and not intent_changed:
                    continue  # user is mid-sentence: don't spend a call on a stale instruction
                frame, oldest = self.slot.consume()
                if frame is None:  # nothing captured yet; retry shortly
                    await asyncio.sleep(0.01)
                    self.wake.set()
                    continue
                frame_changed = (
                    self._last_thumb is None
                    or change_fraction(self._last_thumb, frame.thumb) >= self.cfg.min_change
                )
                if not (intent_changed or frame_changed):  # state_changed() == False
                    continue
                if busy and task is not None:  # BARGE-IN: user changed instruction mid-flight
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    self.tel.inc("barge_in_cancels")
                snap = self.intent.snapshot()
                stimuli = []
                if intent_changed:
                    stimuli.append(snap.speech_end_ts)
                if frame_changed and oldest is not None:
                    stimuli.append(oldest)
                trigger_ts = min(stimuli) if stimuli else now()
                self._last_version, self._last_thumb = snap.version, frame.thumb
                task = asyncio.create_task(
                    self._run_inference(frame, snap, trigger_ts, next(self._batch_ids))
                )
                task.add_done_callback(lambda _t: self.wake.set())
        finally:
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _run_inference(self, frame: Frame, intent: Intent, trigger_ts: float, batch: int) -> None:
        call = CallRecord(start=now())
        self.tel.calls.append(call)
        parser = StreamingJSONParser()
        prompt = build_prompt(intent.text, frame, self.progress.get(intent.version))
        seq = 0
        try:
            async for chunk in self.env.model.stream(prompt):
                for action in parser.feed(chunk):
                    if self.intent.version != intent.version:  # superseded mid-stream
                        call.cancelled = True
                        return
                    # yield to the executor the instant a command is complete
                    await self.queue.put(
                        Command(
                            action,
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
                    )
                    seq += 1
        except asyncio.CancelledError:
            call.cancelled = True
            raise
        except Exception:
            log.exception("inference failed")
            self.tel.inc("infer_errors")
        finally:
            call.end = now()

    # ------------------------------------------------------------------ execute
    def _validate(self, cmd: Command) -> tuple[str, str]:
        if cmd.intent_version != self.intent.version:
            return "dropped_stale_intent", f"v{cmd.intent_version} != v{self.intent.version}"
        latest = self.slot.latest
        if latest is None:
            return "ok", ""
        ref = self._ref[1].thumb if self._ref and self._ref[0] == cmd.batch_id else cmd.thumb
        a = cmd.action
        if a.get("type") == "click":
            x, y, r = a["x"] / 1000, a["y"] / 1000, self.cfg.roi_radius
            d, thr = (
                region_change(ref, latest.thumb, (x - r, y - r, x + r, y + r)),
                self.cfg.roi_drift_threshold,
            )
        else:
            d, thr = change_fraction(ref, latest.thumb), self.cfg.drift_threshold
        if d >= thr:
            status = "dropped_drift" if self.cfg.drift_policy == "drop" else "flagged_drift"
            return status, f"UI drift {d:.2f} >= {thr:.2f}"
        return "ok", ""

    async def execute(self) -> None:
        while True:
            cmd = await self.queue.get()
            status, detail = self._validate(cmd)
            if status.startswith("dropped"):
                self.tel.record(cmd, status, now(), detail)
                continue
            if cmd.action.get("type") == "noop":
                self.tel.record(cmd, "noop", now())
                continue
            await self.env.executor.run(cmd.action)
            self.tel.record(cmd, "flagged_drift" if status == "flagged_drift" else "executed", now(), detail)
            self.progress.add(cmd.intent_version, cmd.action)
            if self.cfg.settle_s:
                await asyncio.sleep(self.cfg.settle_s)  # let the UI react to our own action
            if self.slot.latest is not None:
                self._ref = (
                    cmd.batch_id,
                    self.slot.latest,
                )  # re-base: our own changes aren't drift

    # ------------------------------------------------------------------ run
    async def run(self, duration: float | None = None) -> None:
        await self.env.model.warmup()  # persistent connection + prompt cache primed
        self.env.start()
        tasks = [
            asyncio.ensure_future(c) for c in (self.observe(), self.listen(), self.infer(), self.execute())
        ]
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=duration)
        except TimeoutError:
            pass
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            with contextlib.suppress(Exception):
                await self.env.close()
