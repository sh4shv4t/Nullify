from __future__ import annotations

import re

from nullify.claim_extraction import URL_RE
from nullify.models import ClaimType

NUMERIC_RE = re.compile(r"\b\d+([.,]\d+)?\b|percent|million|billion|population|height|distance", re.I)
CODE_RE = re.compile(
    r"\b(api|sdk|function|class|method|module|package|npm|pip|docker|endpoint|http|json)\b|`[^`]+`",
    re.I,
)
OPINION_RE = re.compile(r"\b(widely|best|better|popular|usually|commonly|should|recommended)\b", re.I)


class ClaimClassifier:
    def classify(self, claim: str, source_url: str | None = None) -> ClaimType:
        if URL_RE.search(claim):
            return ClaimType.CITATION_EXISTENCE
        if CODE_RE.search(claim):
            return ClaimType.CODE_API
        if source_url:
            return ClaimType.SOURCE_GROUNDED
        if NUMERIC_RE.search(claim):
            return ClaimType.FACTUAL_NUMERICAL
        if OPINION_RE.search(claim):
            return ClaimType.FUZZY_OPINION
        return ClaimType.FUZZY_OPINION
