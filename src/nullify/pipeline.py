from __future__ import annotations

from collections import Counter

from nullify.claim_extraction import ClaimExtractor
from nullify.classifier import ClaimClassifier
from nullify.critic import AdversarialLLMCritic
from nullify.models import ClaimType, ClaimVerdict, CritiqueReport, Verdict
from nullify.observability import CritiqueLogger
from nullify.settings import Settings, load_settings
from nullify.verifiers import CitationVerifier, CodeVerifier, SourceGroundedVerifier, WikidataVerifier


class NullifyCritic:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.extractor = ClaimExtractor(self.settings)
        self.classifier = ClaimClassifier()
        self.citation = CitationVerifier(self.settings)
        self.source_grounded = SourceGroundedVerifier(self.settings, self.citation)
        self.wikidata = WikidataVerifier(self.settings)
        self.code = CodeVerifier(self.settings)
        self.llm = AdversarialLLMCritic(self.settings)
        self.logger = CritiqueLogger(self.settings.log_path)

    def verify_claim(
        self,
        claim: str,
        source_url: str | None = None,
        generator_model_family: str | None = None,
    ) -> ClaimVerdict:
        claim_type = self.classifier.classify(claim, source_url)
        if claim_type == ClaimType.FACTUAL_NUMERICAL:
            verdict = self.wikidata.verify(claim, source_url)
            if verdict.verdict != Verdict.UNCERTAIN:
                return self._log(verdict)
            fallback = self.llm.verify(claim, source_url, generator_model_family)
            fallback.reasoning_trace.insert(0, "Wikidata could not deterministically settle the claim.")
            return self._log(fallback)
        if claim_type == ClaimType.SOURCE_GROUNDED:
            return self._log(self.source_grounded.verify(claim, source_url))
        if claim_type == ClaimType.CITATION_EXISTENCE:
            return self._log(self.citation.verify(claim, source_url))
        if claim_type == ClaimType.CODE_API:
            verdict = self.code.verify(claim, source_url)
            if verdict.verdict == Verdict.UNCERTAIN:
                verdict.reasoning_trace.append("LLM fallback suppressed for code claims until sandbox is wired.")
            return self._log(verdict)
        return self._log(self.llm.verify(claim, source_url, generator_model_family))

    def critique_response(
        self,
        full_response: str,
        source_url: str | None = None,
        generator_model_family: str | None = None,
    ) -> CritiqueReport:
        claims = self.extractor.extract(full_response)
        verdicts = [
            self.verify_claim(claim, source_url, generator_model_family)
            for claim in claims
            if claim.strip()
        ]
        overall = self._overall_verdict(verdicts)
        return CritiqueReport(
            response=full_response,
            verdicts=verdicts,
            overall_verdict=overall,
            summary=self._summary(verdicts, overall),
        )

    def _log(self, verdict: ClaimVerdict) -> ClaimVerdict:
        self.logger.write(verdict)
        return verdict

    @staticmethod
    def _overall_verdict(verdicts: list[ClaimVerdict]) -> Verdict:
        if not verdicts:
            return Verdict.UNCERTAIN
        if any(v.verdict == Verdict.NULLIFIED for v in verdicts):
            return Verdict.NULLIFIED
        if all(v.verdict == Verdict.VERIFIED for v in verdicts):
            return Verdict.VERIFIED
        return Verdict.UNCERTAIN

    @staticmethod
    def _summary(verdicts: list[ClaimVerdict], overall: Verdict) -> str:
        counts = Counter(v.verdict.value for v in verdicts)
        return (
            f"{overall.value}: "
            f"{counts.get('VERIFIED', 0)} verified, "
            f"{counts.get('NULLIFIED', 0)} nullified, "
            f"{counts.get('UNCERTAIN', 0)} uncertain."
        )
