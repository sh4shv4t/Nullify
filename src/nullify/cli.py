from __future__ import annotations

import json
from typing import Optional

import typer

from nullify.models import ClaimVerdict, CritiqueReport
from nullify.pipeline import NullifyCritic

app = typer.Typer(help="Nullify: AI that argues back.")


@app.command()
def verify(
    claim: str = typer.Argument(..., help="Atomic claim to verify."),
    source_url: Optional[str] = typer.Option(None, "--source-url", "-s"),
    generator_model_family: Optional[str] = typer.Option(None, "--generator-model-family"),
    json_output: bool = typer.Option(False, "--json", help="Emit composable JSON."),
) -> None:
    verdict = NullifyCritic().verify_claim(claim, source_url, generator_model_family)
    if json_output:
        typer.echo(json.dumps(verdict.model_dump(mode="json"), indent=2))
        return
    _print_verdict(1, verdict)


@app.command()
def critique(
    response: str = typer.Argument(..., help="Full AI response to critique."),
    source_url: Optional[str] = typer.Option(None, "--source-url", "-s"),
    generator_model_family: Optional[str] = typer.Option(None, "--generator-model-family"),
    json_output: bool = typer.Option(False, "--json", help="Emit composable JSON."),
) -> None:
    report = NullifyCritic().critique_response(response, source_url, generator_model_family)
    if json_output:
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2))
        return
    _print_report(report)


def _print_report(report: CritiqueReport) -> None:
    for idx, verdict in enumerate(report.verdicts, start=1):
        _print_verdict(idx, verdict)
    typer.echo(report.summary)


def _print_verdict(index: int, verdict: ClaimVerdict) -> None:
    label = verdict.verdict.value.ljust(10)
    confidence = f"{verdict.confidence:.2f}"
    method = verdict.verification_method.value.ljust(8)
    typer.echo(f'[{index}] {label} {confidence}   {method} "{verdict.original_claim}"')
