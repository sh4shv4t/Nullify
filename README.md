# Nullify

**AI that argues back.**

Nullify is an adversarial verification layer for AI agents. It is not a chatbot,
filter, or standalone fact-checking product. It sits inside existing AI workflows
and attacks claims before users trust them.

The MVP is an MCP server exposing:

- `verify_claim(claim, source_url?)`
- `critique_response(full_response, source_url?)`

## Philosophy

Nullify is deterministic first and LLM last.

```text
Claim -> classify claim type
  -> factual/numerical   -> Wikidata SPARQL
  -> source-grounded     -> MiniCheck/AlignScore-style NLI
  -> citation existence  -> requests + BeautifulSoup + rapidfuzz
  -> code/API claim      -> Docker/e2b sandbox adapter
  -> fuzzy/opinion       -> adversarial LLM critic only as fallback
```

The project explicitly avoids "LLM checks LLM" as the default architecture. LLMs
are useful for decomposition and hard fuzzy cases, but the preferred verifier is
deterministic, inspectable, and cheap.

## Verification Problems

Nullify keeps two problems separate in code:

- **Faithfulness:** does the AI claim follow from the cited source? NLI handles this.
- **Validity:** is the source reliable, reachable, and current? Retrieval and heuristics handle this.

## Output Contract

Every claim verdict includes:

- original claim
- verification method
- verdict: `VERIFIED`, `NULLIFIED`, or `UNCERTAIN`
- confidence score from `0` to `1`
- reasoning trace

Example CLI output:

```text
[1] VERIFIED   0.94   NLI      "The Eiffel Tower is 330m tall"
[2] NULLIFIED  0.89   WIKIDATA "France's population is 60 million"
[3] UNCERTAIN  0.51   LLM      "This approach is widely adopted"
```

## Install

From a checkout:

```powershell
pip install -e .
```

After publishing, the intended zero-friction path is:

```powershell
uvx nullify-ai-critic
```

## MCP Usage

Run the MCP server:

```powershell
nullify-mcp
```

Example Cursor/Claude MCP config:

```json
{
  "mcpServers": {
    "nullify": {
      "command": "nullify-mcp"
    }
  }
}
```

## CLI Usage

```powershell
nullify verify "France's population is 60 million"
nullify critique "France's population is 60 million. This is widely adopted."
nullify verify "The docs say X" --source-url "https://example.com/docs"
```

Use `--json` for downstream agent pipelines.

## Configuration

Nullify works with no paid services. Optional keys unlock stronger fallbacks:

- `NULLIFY_GEMINI_API_KEY` or `GOOGLE_API_KEY`: Gemini Flash for claim decomposition and last-resort adversarial critique.
- `NULLIFY_GEMINI_MODEL`: defaults to `gemini-1.5-flash`.
- `NULLIFY_HF_TOKEN` or `HF_TOKEN`: optional HuggingFace token for MiniCheck/AlignScore-style NLI.
- `NULLIFY_HF_NLI_MODEL`: defaults to `lytang/MiniCheck-Flan-T5-Large`.
- `NULLIFY_LOG_PATH`: JSONL critique log path.

## Observability

Each claim verdict is appended to a JSONL log containing claim, source, method,
verdict, confidence, trace, and timestamp. This dataset is intentionally useful:
it can become the training/evaluation corpus for future open-weight critics.

## Roadmap

1. Harden MCP server and package publishing.
2. Add Docker/e2b deterministic sandbox checks for code/API claims.
3. Add active retrieval adapters for Exa/Tavily as BYOK upgrades.
4. Build browser extension badges for Claude.ai and ChatGPT.
5. Add LLM proxy mode for base-URL compatible interception.

## Brand

- Primary: `#00FF94`
- Background: `#0A0A0F`
- Nullified: `#FF4444`
- Uncertain: `#FFB800`
- UI type: Inter
- Verdict type: JetBrains Mono

Logo direction: a geometric null symbol or slash-through `N/`, monochrome by
default with an acid-green accent variant.
