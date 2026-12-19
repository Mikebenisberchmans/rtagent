from __future__ import annotations

import asyncio
import hashlib
import json
import time
import zlib
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .config import Config
from .types import Frame

# Keep this prefix STABLE and first: providers cache on the longest identical prefix
# (OpenAI/Gemini implicit caching kick in at ~1k tokens; pad with few-shot examples if needed).
SYSTEM_PROMPT = """You are a real-time computer-use agent controlling a Windows desktop.
You receive: the user's current INSTRUCTION, the actions ALREADY EXECUTED for it, and a screenshot.
Reply with ONLY the remaining actions, as newline-delimited JSON objects (NDJSON), one action per
object, in execution order. No prose, no markdown fences. Emit each action as soon as it is known.
Coordinates are normalised 0..1000 (x right, y down).
Action schema:
  {"type":"click","x":int,"y":int,"note":str?}
  {"type":"type","text":str}
  {"type":"key","key":str}            e.g. "enter", "win", "ctrl+c"
  {"type":"scroll","dy":int}
  {"type":"wait","ms":int}
  {"type":"noop"}                      when nothing remains to be done
If the screen shows an unexpected dialog/popup, dismiss it first, then continue the instruction.
Example:
INSTRUCTION: open notepad
ALREADY EXECUTED: []
{"type":"key","key":"win"}
{"type":"type","text":"notepad"}
{"type":"key","key":"enter"}
"""


@dataclass(slots=True)
class Prompt:
    system: str
    user_text: str
    frame: Frame | None
    instruction: str
    progress: list[dict[str, Any]]

    def key(self) -> str:
        return hashlib.sha1(self.user_text.encode()).hexdigest()[:16]


def build_prompt(instruction: str, frame: Frame | None, progress: list[dict[str, Any]]) -> Prompt:
    user = (
        f"INSTRUCTION: {instruction or '(none)'}\n"
        f"ALREADY EXECUTED: {json.dumps(progress, separators=(',', ':'))}\n"
        "SCREEN: see attached image. Emit the remaining actions."
    )
    return Prompt(SYSTEM_PROMPT, user, frame, instruction, progress)


class ProgressLog:
    """Actions executed per intent version -> goes into the prompt so re-planning (after a
    drift drop or a barge-in-free retrigger) doesn't repeat finished steps."""

    def __init__(self) -> None:
        self._d: dict[int, list[dict[str, Any]]] = {}

    def add(self, version: int, action: dict[str, Any]) -> None:
        self._d.setdefault(version, []).append(action)

    def get(self, version: int) -> list[dict[str, Any]]:
        return list(self._d.get(version, []))


class StreamingJSONParser:
    """Incremental scanner: feed() text chunks, get back each *complete* top-level JSON object
    the moment its closing brace arrives. Tolerates whitespace, newlines, ``` fences and
    pretty-printed output, and braces/escapes inside strings."""

    def __init__(self) -> None:
        self._cur: list[str] = []
        self._depth = 0
        self._in_str = False
        self._esc = False

    def feed(self, chunk: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ch in chunk:
            if self._depth == 0:
                if ch == "{":
                    self._depth, self._cur = 1, ["{"]
                continue
            self._cur.append(ch)
            if self._in_str:
                if self._esc:
                    self._esc = False
                elif ch == "\\":
                    self._esc = True
                elif ch == '"':
                    self._in_str = False
            elif ch == '"':
                self._in_str = True
            elif ch == "{":
                self._depth += 1
            elif ch == "}":
                self._depth -= 1
                if self._depth == 0:
                    try:
                        obj = json.loads("".join(self._cur))
                        if isinstance(obj, dict):
                            out.append(obj)
                    except json.JSONDecodeError:
                        pass
                    self._cur = []
        return out


class ModelClient(Protocol):
    def stream(self, prompt: Prompt) -> AsyncIterator[str]: ...
    async def warmup(self) -> None: ...
    async def aclose(self) -> None: ...


class MockModel:
    """Deterministic stand-in with a configurable latency profile (TTFT + tokens/sec).
    Jitter is a pure function of the prompt, so repeated runs behave identically."""

    def __init__(self, ttft_s: float, tok_s: float) -> None:
        self.ttft, self.tok_s = ttft_s, tok_s

    async def warmup(self) -> None:
        pass

    async def aclose(self) -> None:
        pass

    @staticmethod
    def _plan(p: Prompt) -> list[dict[str, Any]]:
        text = p.instruction.lower().strip()
        for marker in ("actually", "no wait", "scratch that"):
            if marker in text:
                text = text.rsplit(marker, 1)[1].strip()
        plan: list[dict[str, Any]] = []
        if "notepad" in text:
            plan = [
                {"type": "click", "x": 20, "y": 980, "note": "start"},
                {"type": "type", "text": "notepad"},
                {"type": "key", "key": "enter"},
                {"type": "type", "text": "hello"},
            ]
        elif "calculator" in text or "browser" in text:
            app = "calculator" if "calculator" in text else "browser"
            plan = [
                {"type": "key", "key": "win"},
                {"type": "type", "text": app},
                {"type": "key", "key": "enter"},
            ]
        elif text.startswith("type "):
            plan = [{"type": "type", "text": text[5:]}]
        scene = p.frame.meta.get("scene") if p.frame else None
        if scene == "popup":  # a vision model would see this on the screenshot
            plan.insert(0, {"type": "click", "x": 500, "y": 500, "note": "dismiss popup"})
        remaining = [a for a in plan if a not in p.progress]
        return remaining or [{"type": "noop"}]

    async def stream(self, prompt: Prompt) -> AsyncIterator[str]:
        scene = str(prompt.frame.meta.get("scene")) if prompt.frame else ""
        h = zlib.crc32((prompt.user_text + scene).encode())
        jitter = 1 + 0.1 * (((h % 2000) / 1000) - 1)
        await asyncio.sleep(self.ttft * jitter)
        for action in self._plan(prompt):
            text = json.dumps(action, separators=(",", ":")) + "\n"
            half = len(text) // 2
            yield text[:half]  # exercises the incremental parser
            await asyncio.sleep(len(text) / 4 / self.tok_s * jitter)
            yield text[half:]


class OpenAICompatModel:
    """Any OpenAI-compatible streaming /chat/completions endpoint with vision input:
    OpenAI, Gemini (…/v1beta/openai/), Groq, vLLM, etc. One persistent httpx client (HTTP/2
    when `h2` is installed) so TLS + connection setup is paid once, in warmup()."""

    def __init__(self, base_url: str, api_key: str, model: str, extra_body: str = "") -> None:
        try:
            import h2  # noqa: F401

            http2 = True
        except ImportError:
            http2 = False
        self.model = model
        self.extra: dict[str, Any] = json.loads(extra_body) if extra_body else {}
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            http2=http2,
            timeout=httpx.Timeout(30.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=120),
        )

    async def _body(self, p: Prompt, max_tokens: int) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": p.user_text}]
        if p.frame is not None:
            import base64

            jpg = base64.b64encode(await p.frame.encode()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpg}"}})
        return {
            "model": self.model,
            "stream": True,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": p.system},
                {"role": "user", "content": content},
            ],
            **self.extra,
        }

    async def warmup(self) -> None:
        """Open the connection and prime the provider's prefix cache with the system prompt."""
        p = build_prompt("(warmup)", None, [])
        async for _ in self.stream(p, max_tokens=1):
            break

    async def stream(self, prompt: Prompt, max_tokens: int = 512) -> AsyncIterator[str]:
        body = await self._body(prompt, max_tokens)
        async with self._client.stream("POST", "/chat/completions", json=body) as r:
            if r.status_code >= 400:
                raise RuntimeError(f"model HTTP {r.status_code}: {(await r.aread())[:300]!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content")
                except (KeyError, IndexError, json.JSONDecodeError):
                    continue
                if delta:
                    yield delta
        # leaving the `async with` early (cancellation = barge-in) closes the HTTP/2 stream

    async def aclose(self) -> None:
        await self._client.aclose()


class RecordingModel:
    """Wraps a real model and appends each response (with inter-chunk timing) to JSONL so it
    can be replayed offline by ReplayModel."""

    def __init__(self, inner: ModelClient, path: str) -> None:
        self.inner, self.path = inner, path

    async def warmup(self) -> None:
        await self.inner.warmup()

    async def aclose(self) -> None:
        await self.inner.aclose()

    async def stream(self, prompt: Prompt) -> AsyncIterator[str]:
        chunks: list[tuple[float, str]] = []
        t0 = time.monotonic()
        try:
            async for c in self.inner.stream(prompt):
                chunks.append((time.monotonic() - t0, c))
                yield c
        finally:
            if chunks:
                with open(self.path, "a", encoding="utf-8") as f:  # noqa: ASYNC230 (tiny append)
                    f.write(json.dumps({"key": prompt.key(), "chunks": chunks}) + "\n")


class ReplayModel:
    """Replays recorded responses with their recorded timing. Keyed by a hash of the prompt
    TEXT (instruction + progress), not the pixels -- fine for deterministic benchmarking."""

    def __init__(self, path: str) -> None:
        self.table: dict[str, list[tuple[float, str]]] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                self.table.setdefault(rec["key"], [tuple(c) for c in rec["chunks"]])

    async def warmup(self) -> None:
        pass

    async def aclose(self) -> None:
        pass

    async def stream(self, prompt: Prompt) -> AsyncIterator[str]:
        chunks = self.table.get(prompt.key(), [(0.1, '{"type":"noop"}\n')])
        t0 = time.monotonic()
        for at, text in chunks:
            delay = at - (time.monotonic() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            yield text


def make_model(cfg: Config) -> ModelClient:
    if cfg.model == "mock":
        return MockModel(cfg.mock_ttft_s, cfg.mock_tok_s)
    if cfg.model == "replay":
        return ReplayModel(cfg.replay_path)
    if cfg.model == "openai":
        m: ModelClient = OpenAICompatModel(cfg.base_url, cfg.api_key, cfg.model_name, cfg.extra_body)
        return RecordingModel(m, cfg.record_path) if cfg.record_path else m
    raise ValueError(f"unknown RT_MODEL={cfg.model!r}")
