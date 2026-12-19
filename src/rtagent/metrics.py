from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .sim import Scenario
    from .types import Command


@dataclass(slots=True)
class ExecRecord:
    batch_id: int
    seq: int
    action: dict[str, Any]
    intent_text: str
    intent_version: int
    frame_id: int
    frame_scene: str | None
    trigger_ts: float
    created_ts: float
    ts: float  # execution (or drop) time
    status: str  # executed | flagged_drift | noop | dropped_stale_intent | dropped_drift
    detail: str = ""


@dataclass(slots=True)
class CallRecord:
    start: float
    end: float = 0.0
    idle: bool = False  # nothing new (no frame change, no intent change) at call time
    cancelled: bool = False


@dataclass
class Telemetry:
    counters: Counter[str] = field(default_factory=Counter)
    records: list[ExecRecord] = field(default_factory=list)
    calls: list[CallRecord] = field(default_factory=list)

    def inc(self, key: str, n: int = 1) -> None:
        self.counters[key] += n

    def record(self, cmd: Command, status: str, ts: float, detail: str = "") -> None:
        self.records.append(
            ExecRecord(
                cmd.batch_id,
                cmd.seq,
                cmd.action,
                cmd.intent_text,
                cmd.intent_version,
                cmd.frame_id,
                cmd.frame_scene,
                cmd.trigger_ts,
                cmd.created_ts,
                ts,
                status,
                detail,
            )
        )
        self.inc(f"cmd_{status}")


def _pct(xs: list[float], q: float) -> float | None:
    return float(np.percentile(xs, q)) if xs else None

DETECTION_GRACE_S = 0.1  # blind window of any frame-based detector (capture period + diff + scheduling)


def summarize(
    tel: Telemetry,
    scenario: Scenario | None = None,
    t0: float = 0.0,
    grace_s: float = DETECTION_GRACE_S,
) -> dict[str, Any]:
    """Latency stats are computed over actions executed from a *valid* (non-superseded)
    intent. Latency = execution time - earliest stimulus behind the inference call.

    An action counts as "executed on a drifted UI" only if the screen had already changed
    more than `grace_s` before it ran; changes inside that window are undetectable by any
    frame-based detector, so they are not counted against the agent."""
    executed = [r for r in tel.records if r.status in ("executed", "flagged_drift")]
    stale_exec = [
        r
        for r in executed
        if scenario is not None and r.intent_text and r.intent_text not in scenario.final_texts
    ]
    stale_ids = {id(r) for r in stale_exec}
    valid = [r for r in executed if id(r) not in stale_ids]
    e2e = [(r.ts - r.trigger_ts) * 1000 for r in valid]
    first: dict[int, ExecRecord] = {}
    for r in valid:
        if r.batch_id not in first or r.ts < first[r.batch_id].ts:
            first[r.batch_id] = r
    ttfa = [(r.ts - r.trigger_ts) * 1000 for r in first.values()]
    drift_exec = 0
    if scenario is not None:
        drift_exec = sum(
            1
            for r in executed
            if r.frame_scene is not None and r.frame_scene != scenario.scene_at(r.ts - t0 - grace_s)
        )
    c = tel.counters
    calls = len(tel.calls)
    idle = sum(1 for x in tel.calls if x.idle)
    return {
        "ttfa_p50_ms": _pct(ttfa, 50),
        "ttfa_p95_ms": _pct(ttfa, 95),
        "ttfa_n": len(ttfa),
        "e2e_p50_ms": _pct(e2e, 50),
        "e2e_p95_ms": _pct(e2e, 95),
        "e2e_n": len(e2e),
        "model_calls": calls,
        "idle_calls": idle,
        "calls_cancelled": sum(1 for x in tel.calls if x.cancelled),
        "frames_captured": c["frames_captured"],
        "frames_dropped_unchanged": c["frames_dropped_unchanged"],
        "frames_overwritten": c["frames_overwritten"],
        "cmds_executed": len(executed),
        "cmds_dropped_stale_intent": c["cmd_dropped_stale_intent"],
        "cmds_dropped_drift": c["cmd_dropped_drift"],
        "cmds_flagged_drift": c["cmd_flagged_drift"],
        "stale_actions_executed": len(stale_exec),
        "actions_on_drifted_ui": drift_exec,
        "stt_audio_s_sent": c["stt_chunks_sent"] * 0.03,
        "stt_audio_s_total": c["stt_chunks_total"] * 0.03,
    }