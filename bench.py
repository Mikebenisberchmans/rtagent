"""Sequential vs Concurrent benchmark on the deterministic simulated scenario.

uv run python bench.py                      # default mock model profile
uv run python bench.py --runs 3 --ttft 0.5  # slower model
uv run python bench.py --timeline           # per-action execution log for both agents
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from rtagent.concurrent_agent import ConcurrentAgent
from rtagent.config import Config
from rtagent.factory import build_env
from rtagent.metrics import Telemetry, summarize
from rtagent.sequential_agent import SequentialAgent
from rtagent.sim import default_scenario
from rtagent.util import timer_resolution


async def run_one(kind: str, cfg: Config) -> tuple[Telemetry, dict[str, Any], float]:
    sc = default_scenario()
    env = build_env(cfg, sc)
    tel = Telemetry()
    agent = ConcurrentAgent(env, cfg, tel) if kind == "concurrent" else SequentialAgent(env, cfg, tel)
    await agent.run(sc.duration)
    s = summarize(tel, sc, env.t0)
    s["frames_never_seen"] = (
        max(0, int(sc.duration * cfg.fps) - s["frames_captured"]) if kind == "sequential" else 0
    )
    return tel, s, env.t0


def merge(runs: list[dict[str, Any]], tels: list[Telemetry], t0s: list[float], key: str) -> dict[str, Any]:
    """Latency percentiles over pooled samples from all runs; counters averaged."""
    import numpy as np

    out: dict[str, Any] = {}
    for k in runs[0]:
        vals = [r[k] for r in runs if r[k] is not None]
        out[k] = float(np.mean(vals)) if vals else None
    for name, field in (("ttfa", "ttfa"), ("e2e", "e2e")):
        pooled: list[float] = []
        for tel in tels:
            pooled += _samples(tel, name)
        if pooled:
            out[f"{field}_p50_ms"] = float(np.percentile(pooled, 50))
            out[f"{field}_p95_ms"] = float(np.percentile(pooled, 95))
    return out


def _samples(tel: Telemetry, which: str) -> list[float]:
    from rtagent.sim import default_scenario

    finals = default_scenario().final_texts
    ex = [
        r
        for r in tel.records
        if r.status in ("executed", "flagged_drift") and (not r.intent_text or r.intent_text in finals)
    ]
    if which == "e2e":
        return [(r.ts - r.trigger_ts) * 1000 for r in ex]
    first: dict[int, Any] = {}
    for r in ex:
        if r.batch_id not in first or r.ts < first[r.batch_id].ts:
            first[r.batch_id] = r
    return [(r.ts - r.trigger_ts) * 1000 for r in first.values()]


def fmt(v: Any, unit: str = "", digits: int = 0) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}{unit}"


def delta(seq: float | None, con: float | None, lower_better: bool = True) -> str:
    if seq is None or con is None or seq == 0:
        return ""
    if lower_better:
        return f"{seq / con:.1f}x faster" if con > 0 and seq > con else ("same" if seq == con else "slower")
    return ""


def table(s: dict[str, Any], c: dict[str, Any], runs: int) -> str:
    rows: list[tuple[str, str, str, str]] = []

    def add(label: str, k: str, unit: str = "", d: int = 0, latency: bool = False) -> None:
        rows.append((label, fmt(s[k], unit, d), fmt(c[k], unit, d), delta(s[k], c[k]) if latency else ""))

    add("**Time to first action (p50)**", "ttfa_p50_ms", " ms", latency=True)
    add("Time to first action (p95)", "ttfa_p95_ms", " ms", latency=True)
    add("**End-to-end latency (p50)**", "e2e_p50_ms", " ms", latency=True)
    add("End-to-end latency (p95)", "e2e_p95_ms", " ms", latency=True)
    add("Model/API calls", "model_calls", d=1)
    add("  of which idle (nothing new)", "idle_calls", d=1)
    add("  cancelled mid-stream (barge-in)", "calls_cancelled", d=1)
    saved = ""
    if s["model_calls"]:
        saved = f"{100 * (1 - c['model_calls'] / s['model_calls']):.0f}% fewer calls"
    rows[-3] = (rows[-3][0], rows[-3][1], rows[-3][2], saved)
    add("Frames captured", "frames_captured", d=0)
    add("  never observed (loop was busy)", "frames_never_seen", d=0)
    add("  dropped: unchanged (diff gate)", "frames_dropped_unchanged", d=0)
    add("  overwritten in size-1 slot (backpressure)", "frames_overwritten", d=1)
    add("Actions executed", "cmds_executed", d=1)
    add("  dropped: stale intent", "cmds_dropped_stale_intent", d=1)
    add("  dropped: UI drift", "cmds_dropped_drift", d=1)
    add("**Stale-intent actions executed (wrong)**", "stale_actions_executed", d=1)
    add("**Actions executed on a drifted UI**", "actions_on_drifted_ui", d=1)
    add("Audio sent to STT", "stt_audio_s_sent", " s", 1)
    out = [
        f"_Simulated scenario, mock model (runs: {runs}). Latency = execution time − earliest stimulus "
        "(end of speech / first changed frame)._",
        "",
        "| Metric | Sequential | Concurrent | Δ |",
        "|---|---:|---:|---|",
    ]
    out += [f"| {a} | {b} | {c_} | {d} |" for a, b, c_, d in rows]
    return "\n".join(out)


def timeline(tel: Telemetry, t0: float, title: str) -> str:
    lines = [
        f"\n#### {title}",
        "| t (s) | batch | action | status | latency |",
        "|---:|---:|---|---|---:|",
    ]
    for r in tel.records:
        if r.action.get("type") == "noop":
            continue
        lat = f"{(r.ts - r.trigger_ts) * 1000:.0f} ms" if r.status in ("executed", "flagged_drift") else ""
        lines.append(
            f"| {r.ts - t0:.2f} | {r.batch_id} | `{json.dumps(r.action, separators=(',', ':'))}` "
            f"| {r.status} {r.detail} | {lat} |"
        )
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> None:
    cfg = Config.from_env()
    cfg.model, cfg.source, cfg.stt, cfg.executor = "mock", "sim", "mock", "dryrun"
    cfg.mock_ttft_s, cfg.mock_tok_s = args.ttft, args.tok_s
    res: dict[str, list[Any]] = {"sequential": [], "concurrent": []}
    for i in range(args.runs):
        for kind in ("sequential", "concurrent"):
            print(f"[run {i + 1}/{args.runs}] {kind} ...", flush=True)
            res[kind].append(await run_one(kind, cfg))
    summ = {k: merge([r[1] for r in v], [r[0] for r in v], [r[2] for r in v], k) for k, v in res.items()}
    print("\n## Sequential vs Concurrent\n")
    print(table(summ["sequential"], summ["concurrent"], args.runs))
    if args.timeline:
        for k in ("sequential", "concurrent"):
            print(timeline(res[k][0][0], res[k][0][2], f"{k} (run 1)"))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:  # noqa: ASYNC230
            json.dump(summ, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--ttft", type=float, default=0.35, help="mock time-to-first-token (s)")
    ap.add_argument("--tok-s", type=float, default=120.0, help="mock tokens/second")
    ap.add_argument("--timeline", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    with timer_resolution(1):
        asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
