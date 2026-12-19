from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T", str, int, float)


def _env(name: str, default: T) -> T:
    raw = os.environ.get(name)
    return default if raw is None else type(default)(raw)


@dataclass(slots=True)
class Config:
    # --- vision / observe
    fps: int = 30
    min_change: float = 0.015  # fraction of 16x16 grid cells that must change to count as "changed"
    drift_threshold: float = 0.05  # global change (non-pointer commands)
    roi_drift_threshold: float = 0.25  # fraction of ROI cells changed (pointer commands)
    roi_radius: float = 0.12  # normalised radius around click target
    drift_policy: str = "drop"  # "drop" | "flag"
    settle_s: float = 0.0  # wait after an action before re-basing drift reference (live: ~0.15)
    # --- audio / listen
    chunk_s: float = 0.03
    vad_rms: float = 500.0
    vad_hangover_s: float = 0.30
    utt_gap_s: float = 0.8  # silence that ends an utterance
    commit_s: float = 0.24  # transcript must be stable this long before it becomes an Intent
    queue_size: int = 64
    # --- plug-ins (all RT_* env vars)
    source: str = "sim"  # sim | live
    model: str = "mock"  # mock | openai | replay
    stt: str = "mock"  # mock | whisper
    executor: str = "dryrun"  # dryrun | pyautogui
    base_url: str = ""
    api_key: str = ""
    model_name: str = ""
    extra_body: str = ""  # JSON merged into request body (e.g. cache keys)
    stt_base_url: str = ""
    stt_api_key: str = ""
    stt_model: str = "whisper-large-v3-turbo"
    record_path: str = ""  # RT_RECORD: write live responses to JSONL
    replay_path: str = ""  # RT_REPLAY: replay JSONL
    # --- mock model latency profile
    mock_ttft_s: float = 0.35
    mock_tok_s: float = 120.0
    exec_cost_s: float = 0.005

    @classmethod
    def from_env(cls) -> Config:
        c = cls()
        c.source = _env("RT_SOURCE", c.source)
        c.model = _env("RT_MODEL", c.model)
        c.stt = _env("RT_STT", c.stt)
        c.executor = _env("RT_EXECUTOR", c.executor)
        c.base_url = _env("RT_BASE_URL", c.base_url)
        c.api_key = _env("RT_API_KEY", c.api_key)
        c.model_name = _env("RT_MODEL_NAME", c.model_name)
        c.extra_body = _env("RT_EXTRA_BODY", c.extra_body)
        c.stt_base_url = _env("RT_STT_BASE_URL", c.stt_base_url)
        c.stt_api_key = _env("RT_STT_API_KEY", c.stt_api_key)
        c.stt_model = _env("RT_STT_MODEL", c.stt_model)
        c.record_path = _env("RT_RECORD", c.record_path)
        c.replay_path = _env("RT_REPLAY", c.replay_path)
        c.mock_ttft_s = _env("RT_MOCK_TTFT", c.mock_ttft_s)
        c.mock_tok_s = _env("RT_MOCK_TOK_S", c.mock_tok_s)
        c.drift_policy = _env("RT_DRIFT_POLICY", c.drift_policy)
        c.settle_s = _env("RT_SETTLE_S", c.settle_s)
        if c.source == "live" and "RT_SETTLE_S" not in os.environ:
            c.settle_s = 0.15
        return c
