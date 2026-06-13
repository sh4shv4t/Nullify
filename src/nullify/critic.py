from __future__ import annotations

import json

import requests

from nullify.models import ClaimType, ClaimVerdict, Verdict, VerificationMethod
from nullify.settings import Settings


class AdversarialLLMCritic:
    """Last-resort critic.

    This intentionally asks the model to argue against the claim first. Nullify is
    a red-teamer, not a helper: the generator's conclusion is treated as hostile
    input until it survives counterevidence.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def verify(
        self,
        claim: str,
        source_url: str | None = None,
        generator_model_family: str | None = None,
    ) -> ClaimVerdict:
        if not self.settings.gemini_api_key:
            return ClaimVerdict(
                original_claim=claim,
                verification_method=VerificationMethod.LLM,
                verdict=Verdict.UNCERTAIN,
                confidence=0.3,
                reasoning_trace=[
                    "No deterministic method applied.",
                    "No Gemini API key configured for last-resort adversarial critique.",
                ],
                claim_type=ClaimType.FUZZY_OPINION,
                source_url=source_url,
            )

        prompt = self._prompt(claim, source_url, generator_model_family)
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent"
        )
        try:
            response = requests.post(
                url,
                params={"key": self.settings.gemini_api_key},
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=self.settings.request_timeout_seconds,
            )
            response.raise_for_status()
            text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
            data = self._json_from_text(text)
            verdict = Verdict(data.get("verdict", Verdict.UNCERTAIN))
            confidence = float(data.get("confidence", 0.55))
            trace = data.get("reasoning_trace", [])
            if isinstance(trace, str):
                trace = [trace]
            return ClaimVerdict(
                original_claim=claim,
                verification_method=VerificationMethod.LLM,
                verdict=verdict,
                confidence=max(0.0, min(confidence, 1.0)),
                reasoning_trace=[
                    "Last-resort LLM critic used after deterministic routes did not apply.",
                    *[str(item) for item in trace],
                ],
                claim_type=ClaimType.FUZZY_OPINION,
                source_url=source_url,
            )
        except Exception as exc:
            return ClaimVerdict(
                original_claim=claim,
                verification_method=VerificationMethod.LLM,
                verdict=Verdict.UNCERTAIN,
                confidence=0.35,
                reasoning_trace=[f"LLM critic failed: {exc}."],
                claim_type=ClaimType.FUZZY_OPINION,
                source_url=source_url,
            )

    @staticmethod
    def _prompt(
        claim: str,
        source_url: str | None,
        generator_model_family: str | None,
    ) -> str:
        model_context = (
            f"The generator model family was {generator_model_family}. "
            "Use a different family's priors where possible."
            if generator_model_family
            else "The generator model family is unknown."
        )
        return f"""
You are Nullify, an adversarial AI critic. AI that argues back.

Do not ask whether the claim sounds correct. Your job is to attack it.
First argue the strongest possible opposing case. Look for counterexamples,
missing premises, stale facts, ambiguous wording, and overclaims. Only after
that render a verdict.

{model_context}
Source URL, if any: {source_url or "none"}
Claim: {claim}

Return only JSON:
{{
  "verdict": "VERIFIED" | "NULLIFIED" | "UNCERTAIN",
  "confidence": 0.0,
  "reasoning_trace": ["opposing case", "counterevidence considered", "final reason"]
}}
""".strip()

    @staticmethod
    def _json_from_text(text: str) -> dict:
        cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        return json.loads(cleaned)
