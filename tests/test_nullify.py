from __future__ import annotations

from nullify.classifier import ClaimClassifier
from nullify.models import ClaimType, ClaimVerdict, Verdict, VerificationMethod
from nullify.pipeline import NullifyCritic


def test_classifier_routes_source_grounded_claims() -> None:
    classifier = ClaimClassifier()

    assert classifier.classify("The paper reports 92% accuracy.", "https://example.com") == (
        ClaimType.SOURCE_GROUNDED
    )


def test_classifier_routes_citation_existence_claims() -> None:
    classifier = ClaimClassifier()

    assert classifier.classify("See https://example.com for the release notes.") == (
        ClaimType.CITATION_EXISTENCE
    )


def test_overall_verdict_nullifies_when_any_claim_is_nullified() -> None:
    verdicts = [
        ClaimVerdict(
            original_claim="A",
            verification_method=VerificationMethod.HEURISTIC,
            verdict=Verdict.VERIFIED,
            confidence=0.8,
            reasoning_trace=["ok"],
            claim_type=ClaimType.FUZZY_OPINION,
        ),
        ClaimVerdict(
            original_claim="B",
            verification_method=VerificationMethod.HEURISTIC,
            verdict=Verdict.NULLIFIED,
            confidence=0.8,
            reasoning_trace=["no"],
            claim_type=ClaimType.FUZZY_OPINION,
        ),
    ]

    assert NullifyCritic._overall_verdict(verdicts) == Verdict.NULLIFIED


def test_summary_uses_nullify_labels() -> None:
    verdicts = [
        ClaimVerdict(
            original_claim="A",
            verification_method=VerificationMethod.HEURISTIC,
            verdict=Verdict.UNCERTAIN,
            confidence=0.5,
            reasoning_trace=["unknown"],
            claim_type=ClaimType.FUZZY_OPINION,
        )
    ]

    assert "UNCERTAIN: 0 verified, 0 nullified, 1 uncertain." == NullifyCritic._summary(
        verdicts, Verdict.UNCERTAIN
    )
