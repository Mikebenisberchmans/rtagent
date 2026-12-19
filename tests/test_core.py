from __future__ import annotations

import asyncio

import numpy as np

from rtagent.audio import IntentTracker, MockSTT
from rtagent.concurrent_agent import ConcurrentAgent
from rtagent.config import Config
from rtagent.factory import build_env
from rtagent.metrics import Telemetry
from rtagent.models import StreamingJSONParser
from rtagent.sequential_agent import SequentialAgent
from rtagent.sim import Scenario, SimAudio, default_scenario, make_utterance
from rtagent.types import Command, Frame
from rtagent.vision import FrameSlot, change_fraction, region_change


def test_parser_emits_each_object_when_complete() -> None:
    p = StreamingJSONParser()
    assert p.feed('{"type":"type","text":"a}') == []  # brace inside string, not finished
    assert p.feed('b\\"{"}\n{"type":') == [{"type": "type", "text": 'a}b"{'}]
    assert p.feed('"key","key":"enter"}') == [{"type": "key", "key": "enter"}]
    assert p.feed('```json\n{"a":{"b":1}}\n```') == [{"a": {"b": 1}}]


def test_slot_keeps_only_newest_and_counts_overwrites() -> None:
    tel = Telemetry()
    slot = FrameSlot(tel)
    z = np.zeros((64, 64), np.float32)
    for i in range(4):
        slot.put(Frame(i, float(i), z))
    frame, oldest = slot.consume()
    assert frame is not None and frame.frame_id == 3 and oldest == 0.0
    assert tel.counters["frames_overwritten"] == 3


def test_diff_ignores_noise_and_one_cell_but_sees_popup() -> None:
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 255, (64, 64)).astype(np.float32)
    assert change_fraction(a, a + rng.normal(0, 1.5, a.shape).astype(np.float32)) == 0.0
    b = a.copy()
    b[20:44, 18:46] = 255 - b[20:44, 18:46]
    assert change_fraction(a, b) > 0.1
    assert region_change(a, b, (0.9, 0.9, 1.0, 1.0)) == 0.0


def test_tracker_barge_in_bumps_version_immediately() -> None:
    async def go() -> list[tuple[float, int, str]]:
        cfg = Config()
        sc = Scenario(
            [make_utterance(0.2, [("open the browser", 0.6), ("actually open the calculator", 0)])],
            [],
            3.0,
        )
        audio = SimAudio(sc)
        tr = IntentTracker(MockSTT(), cfg, Telemetry(), vad_gate=True)
        events = []
        audio.start(__import__("time").monotonic())
        t_end = asyncio.get_running_loop().time() + 3.0
        while asyncio.get_running_loop().time() < t_end:
            for c in await audio.poll():
                if await tr.feed(c):
                    events.append((c.ts - audio.t0, tr.intent.version, tr.intent.text))
            await asyncio.sleep(0.01)
        return events

    ev = asyncio.run(go())
    texts = [e[2] for e in ev]
    assert texts[0] == "open the browser"  # committed on the pause
    assert texts[1] == ""  # invalidated as soon as the user kept talking
    assert texts[2] == "open the browser actually open the calculator"
    assert [e[1] for e in ev] == [1, 2, 3]


def _cmd(action: dict[str, object], version: int, thumb: np.ndarray) -> Command:  # type: ignore[type-arg]
    return Command(action, 0, version, 1, 0, 0.0, 0.0, "x", thumb, "desktop")


def test_execute_drops_stale_intent_and_drifted_ui() -> None:
    cfg = Config()
    env = build_env(cfg)
    agent = ConcurrentAgent(env, cfg, Telemetry())
    base = np.full((64, 64), 100, np.float32)
    drifted = base.copy()
    drifted[10:50, 10:50] = 250
    agent.slot.put(Frame(1, 0.0, drifted), new=False)
    agent.intent.version = 5
    assert agent._validate(_cmd({"type": "key", "key": "a"}, 4, base))[0] == "dropped_stale_intent"
    assert agent._validate(_cmd({"type": "key", "key": "a"}, 5, base))[0] == "dropped_drift"
    # a click far from the changed region is still fine (ROI-based check)
    assert agent._validate(_cmd({"type": "click", "x": 20, "y": 20}, 5, base))[0] == "ok"
    agent.slot.put(Frame(2, 0.0, base), new=False)
    assert agent._validate(_cmd({"type": "key", "key": "a"}, 5, base))[0] == "ok"


def test_concurrent_beats_sequential_end_to_end() -> None:
    from rtagent.metrics import summarize

    async def go(kind: str) -> dict[str, object]:
        cfg = Config()
        env = build_env(cfg, default_scenario())
        tel = Telemetry()
        agent = ConcurrentAgent(env, cfg, tel) if kind == "c" else SequentialAgent(env, cfg, tel)
        await agent.run(env.scenario.duration)  # type: ignore[union-attr]
        return summarize(tel, env.scenario, env.t0)

    c, s = asyncio.run(go("c")), asyncio.run(go("s"))
    assert c["ttfa_p50_ms"] < 1000 and c["ttfa_p50_ms"] < s["ttfa_p50_ms"]  # type: ignore[operator]
    assert c["model_calls"] < s["model_calls"] and c["idle_calls"] == 0  # type: ignore[operator]
    assert c["stale_actions_executed"] == 0 and c["actions_on_drifted_ui"] == 0
    assert c["calls_cancelled"] >= 1 and c["cmds_dropped_drift"] >= 1
