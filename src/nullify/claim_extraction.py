from __future__ import annotations

import json
import re

import requests

from nullify.settings import Settings

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
URL_RE = re.compile(r"https?://[^\s)\]}>,]+")


class ClaimExtractor:
    """Atomizes responses into verifiable claims.

    This follows the FActScore lineage: decompose a response first, then score each
    atomic claim independently instead of judging the response as one blob.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def extract(self, response: str) -> list[str]:
        if self.settings.gemini_api_key:
            llm_claims = self._extract_with_gemini(response)
            if llm_claims:
                return llm_claims
        return self._extract_heuristically(response)

    def _extract_with_gemini(self, response: str) -> list[str]:
        prompt = (
            "Extract atomic, independently verifiable claims from the response. "
            "Return only JSON with a top-level key 'claims' containing strings. "
            "Split compound sentences. Ignore pure advice, style, and greetings.\n\n"
            f"Response:\n{response}"
        )
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent"
        )
        try:
            api_response = requests.post(
                url,
                params={"key": self.settings.gemini_api_key},
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=self.settings.request_timeout_seconds,
            )
            api_response.raise_for_status()
            text = api_response.json()["candidates"][0]["content"]["parts"][0]["text"]
            text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
            data = json.loads(text)
            claims = data.get("claims", [])
            return [claim.strip() for claim in claims if isinstance(claim, str) and claim.strip()]
        except Exception:
            return []

    def _extract_heuristically(self, response: str) -> list[str]:
        claims: list[str] = []
        for sentence in SENTENCE_SPLIT_RE.split(response.replace("\n", " ")):
            cleaned = sentence.strip(" -\t")
            if not cleaned:
                continue
            if self._looks_verifiable(cleaned):
                claims.append(cleaned)
        return claims or [response.strip()] if response.strip() else []

    @staticmethod
    def _looks_verifiable(text: str) -> bool:
        lowered = text.lower()
        indicators = [
            " is ",
            " are ",
            " was ",
            " were ",
            " has ",
            " have ",
            " can ",
            " supports ",
            " requires ",
            " introduced ",
        ]
        return bool(URL_RE.search(text) or re.search(r"\d", text) or any(i in lowered for i in indicators))
