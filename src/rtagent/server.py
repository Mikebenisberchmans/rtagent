"""Optional live telemetry dashboard:  uv run rtagent serve --agent concurrent  ->  http://localhost:8000"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Any

from .cli import run_agent
from .config import Config
from .metrics import Telemetry, summarize

PAGE = """<!doctype html><meta charset=utf-8><title>rtagent</title>
<style>body{font:14px system-ui;margin:2rem;max-width:960px}pre{background:#111;color:#ddd;padding:1rem;overflow:auto}
td,th{padding:2px 10px;text-align:left}.dropped_stale_intent,.dropped_drift{color:#c33}.executed{color:#2a7}</style>
<h2>rtagent telemetry <small id=k></small></h2><div id=m></div><h3>Actions</h3><table id=e></table>
<script>
async function tick(){
 const m=await (await fetch('/api/metrics')).json();
 document.getElementById('k').textContent=m.agent;
 document.getElementById('m').innerHTML='<pre>'+JSON.stringify(m.summary,null,1)+'</pre>';
 const ev=(await (await fetch('/api/events')).json()).slice(-25).reverse();
 document.getElementById('e').innerHTML='<tr><th>batch<th>action<th>status<th>detail</tr>'+ev.map(r=>
  `<tr class=${r.status}><td>${r.batch_id}<td>${JSON.stringify(r.action)}<td>${r.status}<td>${r.detail}</tr>`).join('');
}
setInterval(tick,500);tick();
</script>"""


def serve(agent: str, cfg: Config, port: int) -> None:
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse

    tel = Telemetry()

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(run_agent(agent, cfg, None, tel))
        yield
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    app = FastAPI(lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return PAGE

    @app.get("/api/metrics")
    async def metrics() -> dict[str, Any]:
        return {"agent": agent, "summary": summarize(tel), "counters": dict(tel.counters)}

    @app.get("/api/events")
    async def events() -> list[dict[str, Any]]:
        return [asdict(r) for r in tel.records[-100:]]

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
