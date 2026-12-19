from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging

from .concurrent_agent import ConcurrentAgent
from .config import Config
from .factory import build_env
from .metrics import Telemetry, summarize
from .sequential_agent import SequentialAgent
from .util import timer_resolution


async def run_agent(kind: str, cfg: Config, duration: float | None, tel: Telemetry) -> dict[str, object]:
    env = build_env(cfg)
    agent = ConcurrentAgent(env, cfg, tel) if kind == "concurrent" else SequentialAgent(env, cfg, tel)
    if duration is None and env.scenario is not None:
        duration = env.scenario.duration
    with contextlib.suppress(asyncio.CancelledError):
        await agent.run(duration)
    return summarize(tel, env.scenario, env.t0)


def main() -> None:
    ap = argparse.ArgumentParser(prog="rtagent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one agent (sim+mock by default; configure via RT_* env vars)")
    r.add_argument("--agent", choices=["concurrent", "sequential"], default="concurrent")
    r.add_argument(
        "--duration",
        type=float,
        default=None,
        help="seconds (default: scenario length / forever when live)",
    )
    r.add_argument("--live", action="store_true", help="real screen + mic (RT_SOURCE=live)")
    r.add_argument("-v", "--verbose", action="store_true")
    s = sub.add_parser("serve", help="FastAPI telemetry dashboard (needs the 'dash' extra)")
    s.add_argument("--agent", choices=["concurrent", "sequential"], default="concurrent")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--live", action="store_true")
    args = ap.parse_args()

    cfg = Config.from_env()
    if args.live:
        cfg.source = "live"
        cfg.settle_s = max(cfg.settle_s, 0.15)
    if args.cmd == "serve":
        from .server import serve

        serve(args.agent, cfg, args.port)
        return
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    tel = Telemetry()
    with timer_resolution(1):
        summary = asyncio.run(run_agent(args.agent, cfg, args.duration, tel))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
