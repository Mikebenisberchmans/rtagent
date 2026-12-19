# rtagent — real-time concurrent computer-use agent (prototype)

A decoupled **observe / listen / infer / execute** pipeline on `asyncio`, a **sequential baseline**
that uses the *same* model client, prompt builder and intent logic, and a **deterministic
benchmark** (mock model + simulated screen/mic) so you can compare them without spending credits.

> **Status / honesty note.** Everything in the benchmark path (sim + mock) is tested and passes
> `pytest`, `ruff`, and `mypy --strict`. The *live* pieces — `mss` capture, `sounddevice` mic,
> `pyautogui`, Groq-Whisper STT, and the OpenAI-compatible streaming client — are written but
> were only exercised here against a local fake SSE server (streaming, cancellation, record/replay),
> on Linux. I did not run them on Windows 10 or against a real provider. Expect to tune
> `commit_s`, `vad_rms`, and `settle_s` on real hardware.

## Architecture

```
            ┌────────────── observe() @30fps ──────────────┐
 screen ──► │ grab → 16×16 luminance-grid diff vs last      │
 (mss)      │ published frame; unchanged → drop             │──► latest_frame  (size-1 overwrite slot)
            └───────────────────────────────────────────────┘          │ wake
            ┌────────────── listen() ──────────────────────┐          ▼
 mic ─────► │ energy VAD → (gated) streaming STT →         │   ┌───────────────┐   stream, parse NDJSON
            │ IntentTracker: Intent{text, version}         │──►│   infer()     │──► Command(frame_id,
            └───────────────────────────────────────────────┘   │ state_changed?│     intent_version, …)
                  version bump = barge-in ───────────cancel───► │ cancel/coalesce│          │ asyncio.Queue
                                                                └───────────────┘          ▼
                                                                ┌──────────────────────────────────┐
                                                                │ execute(): validate → run → rebase│
                                                                │  • intent_version != current → drop│
                                                                │  • UI drift since cmd.frame → drop │
                                                                └──────────────────────────────────┘
```

All four loops run under one `asyncio.gather()`. The model client is a pluggable async generator
of text chunks; `StreamingJSONParser` turns it into actions *the instant a closing brace arrives*,
and each action goes straight onto the execution queue (no waiting for the full response).

**Sequential baseline** (`sequential_agent.py`): `capture → read audio → send → wait for the FULL
response → execute everything blindly → repeat`. No diff gate, no VAD gate, no staleness/drift checks.

## The four edge cases

| Edge case | How it's solved | Where |
|---|---|---|
| **Backpressure** (inference slower than capture) | `observe()` never blocks. Changed frames *overwrite* a size-1 `FrameSlot`; the consumer always reads the newest. Overwrites are counted. A frame-only change that arrives while a call is in flight is *coalesced*: it waits for that call, then `state_changed()` compares the newest frame to the one last inferred on (a flicker that returns to the same screen triggers nothing). | `vision.FrameSlot`, `ConcurrentAgent.infer` |
| **UI drift** (screen changes between plan and act) | Each `Command` carries the thumbnail it was planned from. Before running it, `execute()` compares it to the newest frame: pointer commands use an ROI around the click target, others a global changed-cell fraction. Over threshold → dropped (or `RT_DRIFT_POLICY=flag`). The reference is re-based after each executed action (after `settle_s`) so the agent's *own* effects aren't counted as drift. The dropped step is re-planned on the next inference because the prompt includes `ALREADY EXECUTED` actions. | `ConcurrentAgent._validate/execute`, `ProgressLog` |
| **Mid-sentence barge-in** | `IntentTracker` commits a transcript once it's stable for `commit_s` (`version += 1`). If the transcript *changes after a commit*, the intent is invalidated **immediately** (`version += 1`, text cleared) — `infer()` cancels the in-flight task (closing the HTTP/2 stream), and any queued command fails the `intent_version` check. The new call starts when the revised transcript commits. | `audio.IntentTracker`, `ConcurrentAgent.infer` |
| **Cost control** | (1) `observe()` drops frames below `min_change` (1.5% of grid cells) — noise, blinking cursor and clocks never reach the model. (2) `infer()` fires only on `state_changed()` (frame diff **or** intent version change). (3) VAD gates the STT: silence is never sent. (4) Persistent HTTP/2 client + stable prompt prefix first (system prompt + schema) for provider prefix caching; `warmup()` opens the connection and primes the cache. (5) Cancelled calls stop generating tokens. | `observe`, `infer`, `IntentTracker(vad_gate=True)`, `models.OpenAICompatModel` |

## Quick start (Windows 10, PowerShell)

```powershell
# 1. install uv once:  powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
uv sync --all-extras          # runtime + live + dash extras + dev tools

# 2. deterministic benchmark (no network, no credits, no mic/screen)
uv run python bench.py                 # one run (~25 s)
uv run python bench.py --runs 3        # pooled percentiles (~70 s)
uv run python bench.py --timeline      # per-action log of both agents
uv run python bench.py --ttft 0.5 --tok-s 40     # slower model profile

# 3. run a single agent in the simulator (dry-run executor)
uv run rtagent run --agent concurrent
uv run rtagent run --agent sequential

# 4. dashboard (FastAPI) at http://127.0.0.1:8000
uv run rtagent serve --agent concurrent

# 5. quality gates
uv run pytest
uv run ruff check . ; uv run ruff format --check .
uv run mypy
```

### Live mode (real screen + mic + a real model)

```powershell
$env:RT_SOURCE   = "live"                      # mss screen + sounddevice mic
$env:RT_EXECUTOR = "dryrun"                    # START WITH DRY-RUN; switch to "pyautogui" when happy
$env:RT_MODEL    = "openai"                    # any OpenAI-compatible streaming vision endpoint
$env:RT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"   # Gemini; or
                                               # https://api.groq.com/openai/v1 | https://api.openai.com/v1
$env:RT_API_KEY  = "..."
$env:RT_MODEL_NAME = "<a vision-capable fast model, e.g. a Gemini Flash model>"
$env:RT_STT      = "whisper"                   # pseudo-streaming Whisper over HTTP
$env:RT_STT_BASE_URL = "https://api.groq.com/openai/v1"
$env:RT_STT_API_KEY  = "..."
uv run rtagent run --agent concurrent --live
```

`pyautogui` fail-safe is on: slam the mouse into a screen corner to abort.

| Env var | Meaning |
|---|---|
| `RT_SOURCE` `sim`\|`live` | simulator vs real screen/mic |
| `RT_MODEL` `mock`\|`openai`\|`replay` | model backend |
| `RT_STT` `mock`\|`whisper` | speech-to-text backend |
| `RT_EXECUTOR` `dryrun`\|`pyautogui` | action executor |
| `RT_BASE_URL`, `RT_API_KEY`, `RT_MODEL_NAME`, `RT_EXTRA_BODY` | OpenAI-compatible endpoint (`RT_EXTRA_BODY` = JSON merged into the request, e.g. a cache key) |
| `RT_RECORD=path.jsonl` | while using a live model, record responses + timing |
| `RT_MODEL=replay RT_REPLAY=path.jsonl` | replay recordings offline (keyed by prompt *text*, not pixels) |
| `RT_MOCK_TTFT`, `RT_MOCK_TOK_S` | mock model latency profile |
| `RT_DRIFT_POLICY` `drop`\|`flag`, `RT_SETTLE_S` | drift handling |

## Benchmark results

Mock model (TTFT 350 ms, 120 tok/s, ±10% deterministic jitter), 11.5 s scripted scenario, 3 runs
(`uv run python bench.py --runs 3`; measured in a Linux sandbox — rerun on your machine).

_Latency = execution time − earliest stimulus behind that call (end of speech, or first changed frame)._

| Metric | Sequential | Concurrent | Δ |
|---|---:|---:|---|
| **Time to first action (p50)** | 919 ms | 735 ms | 1.3x faster |
| Time to first action (p95) | 1010 ms | 811 ms | 1.2x faster |
| **End-to-end latency (p50)** | 982 ms | 803 ms | 1.2x faster |
| End-to-end latency (p95) | 1025 ms | 1020 ms | ~same |
| Model/API calls | 29 | 6 | 79% fewer |
| &nbsp;&nbsp;of which idle (nothing new) | 22 | 0 | |
| &nbsp;&nbsp;cancelled mid-stream (barge-in) | 0 | 1 | |
| Frames captured | 29 | 345 | |
| &nbsp;&nbsp;never observed (loop was busy) | 316 | 0 | |
| &nbsp;&nbsp;dropped: unchanged (diff gate) | 0 | 338 | |
| &nbsp;&nbsp;overwritten in size-1 slot (backpressure) | 0 | 3 | |
| Actions executed | 13 | 9 | |
| &nbsp;&nbsp;dropped: UI drift | 0 | 1 | |
| **Stale-intent actions executed (wrong)** | 3 | 0 | |
| **Actions executed on a drifted UI** | 5 | 0 | |
| Audio sent to STT | 11.4 s | 3.5 s | 69% less |

### How to read this (what it does and doesn't show)

* **TTFA < 1 s holds for the concurrent agent (p50 ≈ 0.74 s)** *with this model profile*. The floor is
  `STT lag (~80 ms) + commit window (240 ms) + model TTFT (350 ms) + first action`. With a slower model
  (`--ttft 0.5 --tok-s 40`) both agents exceed 1 s (≈1.15 s vs ≈1.35 s p50). The pipeline removes
  *queueing and waiting*, not model latency.
* **The latency win is modest (~1.2–1.3×) for short responses.** It grows with response length because
  the baseline waits for the whole response; for 4-action batches the last action still lands at ~1 s
  in both agents (hence the equal p95).
* **The large wins are correctness and cost**: 79% fewer calls, no stale-intent or drifted-UI actions.
  The baseline numbers vary with loop phase (when its turn happens to fall relative to events).
* "Dropped: stale intent" is 0 in the scenario because barge-in cancels the call *before* its first
  command streams; that queue-level path is covered by `tests/test_core.py` instead.
* The simulated screen is **open-loop** (it doesn't react to actions) and the mock model is rule-based,
  so this measures pipeline behaviour, **not** model accuracy. The baseline's frame-triggered latency
  is slightly *understated* (it only knows the capture time, not when the screen really changed).

## Layout

```
bench.py                 Sequential vs Concurrent -> Markdown table
src/rtagent/
  concurrent_agent.py    observe/listen/infer/execute under asyncio.gather()
  sequential_agent.py    baseline (same model, prompt, IntentTracker)
  vision.py              grid diff, ROI diff, FrameSlot (size-1 overwrite)
  audio.py               EnergyVAD, MockSTT, HttpWhisperSTT, MicAudio, IntentTracker
  models.py              prompt, StreamingJSONParser, Mock / OpenAI-compat / Record / Replay
  executors.py           DryRun, PyAutoGUI
  sim.py                 deterministic scenario, SimScreen, SimAudio
  capture.py             MssScreen (single dedicated thread — mss is thread-local on Windows)
  metrics.py, config.py, factory.py, cli.py, server.py, util.py
tests/test_core.py       parser, slot, diff, barge-in, drift/stale validation, end-to-end sim
```

## Known limitations / next steps

* Whisper-over-HTTP is *pseudo*-streaming (re-transcribes the growing buffer every 600 ms). A true
  streaming STT (WebSocket) would cut the commit-window cost; the `STT` protocol is the seam.
* Energy VAD is crude; swap in Silero/webrtcvad. `commit_s` trades latency vs. spurious mid-sentence commits.
* Speculative inference on a mid-sentence pause costs a call when the user continues (by design here: that's the barge-in demo).
* Drift detection is luminance-grid based (cheap, no model); a pointer-ROI check is the main defence
  against clicking the wrong thing. For high-stakes actions, add a verification screenshot step.
* Image encoding (`Pillow` JPEG, ≤1024 px) happens lazily, only for frames sent to the model.
