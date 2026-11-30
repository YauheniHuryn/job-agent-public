"""OpenAI access: one client, a JSON-schema call helper, and token accounting."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .config import load_secrets

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Rough USD per 1M tokens for the default small model, used only for the run-cost
# estimate in the digest. Not billing-accurate.
PRICE_IN_PER_M = 0.15
PRICE_OUT_PER_M = 0.60
PRICE_EMBED_PER_M = 0.02


class Usage:
    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.embed_tokens = 0

    def add(self, prompt: int = 0, completion: int = 0, embed: int = 0) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.embed_tokens += embed

    @property
    def cost_usd(self) -> float:
        return estimate_cost_usd(
            self.prompt_tokens, self.completion_tokens, self.embed_tokens
        )

    def snapshot(self) -> tuple[int, int, int]:
        return (self.prompt_tokens, self.completion_tokens, self.embed_tokens)


def estimate_cost_usd(prompt: int, completion: int, embed: int = 0) -> float:
    return (
        prompt * PRICE_IN_PER_M
        + completion * PRICE_OUT_PER_M
        + embed * PRICE_EMBED_PER_M
    ) / 1_000_000


USAGE = Usage()


@lru_cache(maxsize=1)
def client():
    secrets = load_secrets()
    if not secrets.has_openai:
        return None
    from openai import OpenAI  # noqa: PLC0415

    return OpenAI(api_key=secrets.openai_api_key)


def available() -> bool:
    return client() is not None


def complete_text(prompt: str, max_tokens: int = 800) -> str | None:
    api = client()
    if api is None:
        log.warning("No OPENAI_API_KEY, skipping LLM call")
        return None
    secrets = load_secrets()
    try:
        resp = api.chat.completions.create(
            model=secrets.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=max_tokens,
        )
    except Exception as exc:  # noqa: BLE001 - never let one call kill the run
        log.error("LLM text call failed: %s", exc)
        return None
    if resp.usage:
        USAGE.add(resp.usage.prompt_tokens, resp.usage.completion_tokens)
    return (resp.choices[0].message.content or "").strip() or None


def complete_json(
    prompt: str,
    schema_model: type[T],
    schema_name: str = "result",
    max_tokens: int = 700,
    retries: int = 1,
) -> T | None:
    """Structured call validated against a pydantic model, with one retry.

    Falls back to plain JSON mode if the model rejects a strict schema, since
    schema support varies by model.
    """
    api = client()
    if api is None:
        return None
    secrets = load_secrets()
    schema = _strict_schema(schema_model)
    response_format: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {"name": schema_name, "schema": schema, "strict": True},
    }

    for attempt in range(retries + 1):
        try:
            resp = api.chat.completions.create(
                model=secrets.openai_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            if "json_schema" in message or "response_format" in message:
                log.warning("Strict schema unsupported, falling back to JSON mode")
                response_format = {"type": "json_object"}
                continue
            log.error("LLM JSON call failed (attempt %d): %s", attempt + 1, message)
            continue

        if resp.usage:
            USAGE.add(resp.usage.prompt_tokens, resp.usage.completion_tokens)
        raw = resp.choices[0].message.content or ""
        try:
            return schema_model.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError) as exc:
            log.warning("Invalid LLM JSON (attempt %d): %s", attempt + 1, str(exc)[:300])
    return None


def embed(texts: list[str]) -> list[list[float]] | None:
    api = client()
    if api is None:
        return None
    secrets = load_secrets()
    try:
        resp = api.embeddings.create(model=secrets.openai_embed_model, input=texts)
    except Exception as exc:  # noqa: BLE001
        log.error("Embedding call failed: %s", exc)
        return None
    if resp.usage:
        USAGE.add(embed=resp.usage.total_tokens)
    return [item.embedding for item in resp.data]


def _strict_schema(model: type[BaseModel]) -> dict:
    """OpenAI strict mode wants every property required and no open objects."""
    schema = model.model_json_schema()
    _harden(schema)
    return schema


def _harden(node: Any) -> None:
    if isinstance(node, dict):
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
            if "properties" in node:
                node["required"] = list(node["properties"].keys())
        # Strict mode rejects `anyOf` siblings and defaults; nullable fields must
        # be expressed as a type union instead.
        node.pop("default", None)
        if "anyOf" in node:
            types = [sub.get("type") for sub in node["anyOf"] if isinstance(sub, dict)]
            if types and all(types):
                node["type"] = types
                node.pop("anyOf")
        for value in list(node.values()):
            _harden(value)
    elif isinstance(node, list):
        for item in node:
            _harden(item)
