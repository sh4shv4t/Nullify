from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from typing import Protocol

import requests
from bs4 import BeautifulSoup
from rapidfuzz import fuzz

from nullify.claim_extraction import URL_RE
from nullify.models import ClaimType, ClaimVerdict, Verdict, VerificationMethod
from nullify.settings import Settings


class Verifier(Protocol):
    def verify(self, claim: str, source_url: str | None = None) -> ClaimVerdict:
        ...


def _verdict(
    *,
    claim: str,
    method: VerificationMethod,
    verdict: Verdict,
    confidence: float,
    trace: list[str],
    claim_type: ClaimType,
    source_url: str | None = None,
) -> ClaimVerdict:
    return ClaimVerdict(
        original_claim=claim,
        verification_method=method,
        verdict=verdict,
        confidence=confidence,
        reasoning_trace=trace,
        claim_type=claim_type,
        source_url=source_url,
    )


@dataclass
class CitationVerifier:
    settings: Settings

    def verify(self, claim: str, source_url: str | None = None) -> ClaimVerdict:
        url = source_url or self._first_url(claim)
        if not url:
            return _verdict(
                claim=claim,
                method=VerificationMethod.CITATION,
                verdict=Verdict.UNCERTAIN,
                confidence=0.2,
                trace=["No URL was available for citation existence verification."],
                claim_type=ClaimType.CITATION_EXISTENCE,
            )

        try:
            html = requests.get(
                url,
                headers={"User-Agent": self.settings.user_agent},
                timeout=self.settings.request_timeout_seconds,
            )
            status = html.status_code
            html.raise_for_status()
            text = _html_to_text(html.text)
            claim_without_url = URL_RE.sub("", claim).strip()
            similarity = fuzz.partial_ratio(claim_without_url.lower(), text.lower()) / 100
            verdict = Verdict.VERIFIED if similarity >= 0.72 else Verdict.UNCERTAIN
            return _verdict(
                claim=claim,
                method=VerificationMethod.CITATION,
                verdict=verdict,
                confidence=max(0.45, min(similarity, 0.95)),
                trace=[
                    f"Fetched citation URL with HTTP {status}.",
                    f"RapidFuzz partial-ratio against page text: {similarity:.2f}.",
                    "Citation exists; textual support is strong enough."
                    if verdict == Verdict.VERIFIED
                    else "Citation exists, but exact textual support was weak.",
                ],
                claim_type=ClaimType.CITATION_EXISTENCE,
                source_url=url,
            )
        except Exception as exc:
            return _verdict(
                claim=claim,
                method=VerificationMethod.CITATION,
                verdict=Verdict.NULLIFIED,
                confidence=0.85,
                trace=[f"Could not fetch citation URL: {exc}."],
                claim_type=ClaimType.CITATION_EXISTENCE,
                source_url=url,
            )

    @staticmethod
    def _first_url(text: str) -> str | None:
        match = URL_RE.search(text)
        return match.group(0) if match else None


@dataclass
class SourceGroundedVerifier:
    settings: Settings
    citation_verifier: CitationVerifier

    def verify(self, claim: str, source_url: str | None = None) -> ClaimVerdict:
        if not source_url:
            return _verdict(
                claim=claim,
                method=VerificationMethod.NLI,
                verdict=Verdict.UNCERTAIN,
                confidence=0.25,
                trace=["Faithfulness verification needs a cited source."],
                claim_type=ClaimType.SOURCE_GROUNDED,
            )

        source = self._fetch_source(source_url)
        if source is None:
            return self.citation_verifier.verify(claim, source_url)

        hf = self._verify_with_huggingface(claim, source)
        if hf:
            return hf

        similarity = fuzz.partial_ratio(claim.lower(), source.lower()) / 100
        verdict = Verdict.VERIFIED if similarity >= 0.68 else Verdict.UNCERTAIN
        return _verdict(
            claim=claim,
            method=VerificationMethod.NLI,
            verdict=verdict,
            confidence=max(0.4, min(similarity, 0.8)),
            trace=[
                "MiniCheck/AlignScore adapter was unavailable; used deterministic lexical entailment fallback.",
                f"RapidFuzz partial-ratio against source text: {similarity:.2f}.",
            ],
            claim_type=ClaimType.SOURCE_GROUNDED,
            source_url=source_url,
        )

    def _fetch_source(self, source_url: str) -> str | None:
        try:
            response = requests.get(
                source_url,
                headers={"User-Agent": self.settings.user_agent},
                timeout=self.settings.request_timeout_seconds,
            )
            response.raise_for_status()
            return _html_to_text(response.text)[:20000]
        except Exception:
            return None

    def _verify_with_huggingface(self, claim: str, source: str) -> ClaimVerdict | None:
        headers = {"Authorization": f"Bearer {self.settings.hf_token}"} if self.settings.hf_token else {}
        payload = {
            "inputs": (
                "Determine whether the claim is supported by the document. "
                f"Document: {source[:6000]}\nClaim: {claim}\nAnswer:"
            )
        }
        try:
            response = requests.post(
                f"https://api-inference.huggingface.co/models/{self.settings.hf_nli_model}",
                headers=headers,
                json=payload,
                timeout=self.settings.request_timeout_seconds,
            )
            if response.status_code >= 400:
                return None
            text = str(response.json()).lower()
            if "support" in text or "entail" in text or "yes" in text:
                verdict, confidence = Verdict.VERIFIED, 0.78
            elif "contradict" in text or "no" in text:
                verdict, confidence = Verdict.NULLIFIED, 0.78
            else:
                verdict, confidence = Verdict.UNCERTAIN, 0.55
            return _verdict(
                claim=claim,
                method=VerificationMethod.NLI,
                verdict=verdict,
                confidence=confidence,
                trace=[
                    f"Queried HuggingFace NLI model {self.settings.hf_nli_model}.",
                    "Mapped model response into Nullify verdict space.",
                ],
                claim_type=ClaimType.SOURCE_GROUNDED,
            )
        except Exception:
            return None


@dataclass
class WikidataVerifier:
    settings: Settings

    def verify(self, claim: str, source_url: str | None = None) -> ClaimVerdict:
        entity = self._extract_population_entity(claim)
        number = self._extract_number(claim)
        if not entity or number is None:
            return _verdict(
                claim=claim,
                method=VerificationMethod.WIKIDATA,
                verdict=Verdict.UNCERTAIN,
                confidence=0.35,
                trace=["Could not map this factual claim into a deterministic Wikidata query."],
                claim_type=ClaimType.FACTUAL_NUMERICAL,
                source_url=source_url,
            )

        actual = self._population_for_entity(entity)
        if actual is None:
            return _verdict(
                claim=claim,
                method=VerificationMethod.WIKIDATA,
                verdict=Verdict.UNCERTAIN,
                confidence=0.4,
                trace=[f"Wikidata lookup did not return a population for '{entity}'."],
                claim_type=ClaimType.FACTUAL_NUMERICAL,
                source_url=source_url,
            )

        ratio = min(number, actual) / max(number, actual)
        verdict = Verdict.VERIFIED if ratio >= 0.95 else Verdict.NULLIFIED
        return _verdict(
            claim=claim,
            method=VerificationMethod.WIKIDATA,
            verdict=verdict,
            confidence=0.9 if verdict == Verdict.NULLIFIED else 0.82,
            trace=[
                f"Mapped claim to entity search term '{entity}'.",
                f"Wikidata population value: {actual:,}; claimed value: {number:,}.",
                f"Relative agreement: {ratio:.2f}.",
            ],
            claim_type=ClaimType.FACTUAL_NUMERICAL,
            source_url=source_url,
        )

    @staticmethod
    def _extract_population_entity(claim: str) -> str | None:
        match = re.search(r"(.+?)'?s population (?:is|was|equals|of)?", claim, re.I)
        if match:
            return match.group(1).strip(" .\"'")
        match = re.search(r"population of ([A-Za-z .'-]+)", claim, re.I)
        return match.group(1).strip(" .\"'") if match else None

    @staticmethod
    def _extract_number(claim: str) -> int | None:
        match = re.search(r"(\d+(?:[.,]\d+)?)\s*(million|billion)?", claim, re.I)
        if not match:
            return None
        value = float(match.group(1).replace(",", ""))
        unit = (match.group(2) or "").lower()
        if unit == "million":
            value *= 1_000_000
        elif unit == "billion":
            value *= 1_000_000_000
        return int(value)

    def _population_for_entity(self, entity: str) -> int | None:
        query = """
        SELECT ?population WHERE {
          ?item rdfs:label ?label.
          FILTER(LANG(?label) = "en")
          FILTER(LCASE(STR(?label)) = LCASE("%s"))
          ?item wdt:P1082 ?population.
        }
        ORDER BY DESC(?population)
        LIMIT 1
        """ % entity.replace('"', '\\"')
        try:
            response = requests.get(
                "https://query.wikidata.org/sparql",
                params={"query": query, "format": "json"},
                headers={"User-Agent": self.settings.user_agent},
                timeout=self.settings.request_timeout_seconds,
            )
            response.raise_for_status()
            bindings = response.json()["results"]["bindings"]
            if not bindings:
                return None
            return int(float(bindings[0]["population"]["value"]))
        except Exception:
            return None


@dataclass
class CodeVerifier:
    settings: Settings

    def verify(self, claim: str, source_url: str | None = None) -> ClaimVerdict:
        return _verdict(
            claim=claim,
            method=VerificationMethod.CODE,
            verdict=Verdict.UNCERTAIN,
            confidence=0.35,
            trace=[
                "Code/API claims are classified separately.",
                "MVP does not execute arbitrary code by default; wire Docker or e2b here for deterministic sandbox checks.",
            ],
            claim_type=ClaimType.CODE_API,
            source_url=source_url,
        )


def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return unescape(" ".join(soup.get_text(" ").split()))
