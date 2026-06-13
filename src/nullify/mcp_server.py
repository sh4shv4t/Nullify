from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from nullify.pipeline import NullifyCritic

mcp = FastMCP("Nullify")
critic = NullifyCritic()


@mcp.tool()
def verify_claim(
    claim: str,
    source_url: str | None = None,
    generator_model_family: str | None = None,
) -> dict[str, Any]:
    """Adversarially verify one atomic claim.

    Deterministic routes are attempted first. The LLM critic is a last resort.
    """

    return critic.verify_claim(
        claim=claim,
        source_url=source_url,
        generator_model_family=generator_model_family,
    ).model_dump(mode="json")


@mcp.tool()
def critique_response(
    full_response: str,
    source_url: str | None = None,
    generator_model_family: str | None = None,
) -> dict[str, Any]:
    """Atomize a full AI response and adversarially verify each claim."""

    return critic.critique_response(
        full_response=full_response,
        source_url=source_url,
        generator_model_family=generator_model_family,
    ).model_dump(mode="json")


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
