from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, HttpUrl


class Verdict(str, Enum):
    VERIFIED = "VERIFIED"
    NULLIFIED = "NULLIFIED"
    UNCERTAIN = "UNCERTAIN"


class ClaimType(str, Enum):
    FACTUAL_NUMERICAL = "factual_numerical"
    SOURCE_GROUNDED = "source_grounded"
    CITATION_EXISTENCE = "citation_existence"
    CODE_API = "code_api"
    FUZZY_OPINION = "fuzzy_opinion"


class VerificationMethod(str, Enum):
    WIKIDATA = "WIKIDATA"
    NLI = "NLI"
    CITATION = "CITATION"
    CODE = "CODE"
    LLM = "LLM"
    HEURISTIC = "HEURISTIC"


class ClaimVerdict(BaseModel):
    original_claim: str
    verification_method: VerificationMethod
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_trace: list[str]
    claim_type: ClaimType
    source_url: HttpUrl | None = None
    checked_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CritiqueReport(BaseModel):
    response: str
    verdicts: list[ClaimVerdict]
    overall_verdict: Verdict
    summary: str
    checked_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
