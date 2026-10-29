"""Claude provider — the only LLM in the SRS (decision 10).

Imported only by generation/base.py; the rest of the pipeline calls generate().

One Messages API call per attempt:
  - structured outputs (output_config.format) force the agreed JSON shape;
  - output_config.effort = settings.llm_effort ("low"): adaptive thinking stays
    on but short, since thinking tokens are billed as output.
The SDK itself retries 429 / 5xx / connection errors (settings.llm_max_retries).
Whatever still fails becomes GenerationError, which the caller turns into an
extractive answer.
"""
from __future__ import annotations

import anthropic

from src.youtube_rag.config import settings
from src.youtube_rag.generation.base import Completion, GenerationError, Usage

_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        if not settings.anthropic_api_key:
            raise GenerationError(
                "ANTHROPIC_API_KEY is empty — paste your key into .env (see .env.example)."
            )
        _client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key,
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
    return _client


def complete(system: str, user: str, schema: dict) -> Completion:
    """Send one request; return the reply text (JSON), stop reason and token usage.

    Raises:
        GenerationError: any API, network or credential failure.
    """
    try:
        response = _get_client().messages.create(
            model=settings.llm_model,
            max_tokens=settings.llm_max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={
                "effort": settings.llm_effort,
                "format": {"type": "json_schema", "schema": schema},
            },
        )
    except anthropic.AuthenticationError as exc:
        raise GenerationError("Anthropic rejected the API key — check .env.") from exc
    except anthropic.PermissionDeniedError as exc:
        raise GenerationError(f"API key lacks permission: {exc.message}") from exc
    except anthropic.RateLimitError as exc:
        raise GenerationError("rate limited by Anthropic (429) after retries.") from exc
    except anthropic.APIStatusError as exc:
        # 400 includes "credit balance is too low"; 404 an unknown model; 5xx outages.
        raise GenerationError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
    except anthropic.APITimeoutError as exc:
        raise GenerationError(f"no reply within {settings.llm_timeout_s:.0f}s.") from exc
    except anthropic.APIConnectionError as exc:
        raise GenerationError("cannot reach the Anthropic API (network).") from exc

    text = next((b.text for b in response.content if b.type == "text"), "")
    return Completion(
        text=text,
        stop_reason=response.stop_reason or "",
        model=response.model,
        usage=Usage(response.usage.input_tokens, response.usage.output_tokens),
    )
