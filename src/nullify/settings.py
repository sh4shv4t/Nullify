from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-1.5-flash"
    hf_token: str | None = None
    hf_nli_model: str = "lytang/MiniCheck-Flan-T5-Large"
    log_path: Path = Path.home() / ".nullify" / "critique-log.jsonl"
    request_timeout_seconds: float = 15.0
    user_agent: str = "NullifyAI/0.1 (+https://github.com/nullify-ai/nullify)"


def load_settings() -> Settings:
    return Settings(
        gemini_api_key=os.getenv("NULLIFY_GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        gemini_model=os.getenv("NULLIFY_GEMINI_MODEL", Settings.gemini_model),
        hf_token=os.getenv("NULLIFY_HF_TOKEN") or os.getenv("HF_TOKEN"),
        hf_nli_model=os.getenv("NULLIFY_HF_NLI_MODEL", Settings.hf_nli_model),
        log_path=Path(os.getenv("NULLIFY_LOG_PATH", str(Settings.log_path))),
        request_timeout_seconds=float(
            os.getenv("NULLIFY_REQUEST_TIMEOUT_SECONDS", Settings.request_timeout_seconds)
        ),
        user_agent=os.getenv("NULLIFY_USER_AGENT", Settings.user_agent),
    )
