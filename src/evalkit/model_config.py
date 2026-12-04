"""Model access: env/.env loading, the Bedrock Converse client, and the price table.

Prices live in prices.yaml (USD per 1M tokens). A model with no entry reports cost as
unknown instead of guessing.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml

TIERS = ("CHEAP_MODEL", "FAST_MODEL", "FALLBACK_MODEL", "STRONG_MODEL", "OPEN_WEIGHT_MODEL")
RETRYABLE_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "ModelTimeoutException",
    "InternalServerException",
    "ModelNotReadyException",
}


class RetryableError(Exception):
    """A transient failure (throttling, timeout). The runner retries these with backoff."""


@dataclass
class ModelResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class ModelClient(Protocol):
    def converse(
        self, model_id: str, system: str, user: str, max_tokens: int, temperature: float
    ) -> ModelResponse: ...


def load_env(path: str | Path = ".env") -> dict[str, str]:
    """Load KEY=VALUE lines from .env into os.environ (existing variables win)."""
    p = Path(path)
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())
    return dict(os.environ)


def resolve_model(spec: str, env: dict[str, str] | None = None) -> str:
    """`FAST_MODEL` -> the inference profile ID in the environment; anything else is a model ID."""
    source: Mapping[str, str] = os.environ if env is None else env
    if spec in TIERS:
        value = source.get(spec, "")
        if not value:
            raise SystemExit(f"{spec} is not set; fill it in .env (see .env.example)")
        return value
    return spec


class BedrockClient:
    """Amazon Bedrock Converse. Transient errors are raised as RetryableError."""

    def __init__(self, region: str | None = None, client: Any = None) -> None:
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "bedrock-runtime",
                region_name=region or os.environ.get("AWS_REGION", "us-east-1"),
                config=Config(retries={"max_attempts": 1}, read_timeout=120),
            )
        self.client = client

    def converse(
        self, model_id: str, system: str, user: str, max_tokens: int, temperature: float
    ) -> ModelResponse:
        from botocore.exceptions import ClientError

        try:
            resp = self.client.converse(
                modelId=model_id,
                system=[{"text": system}] if system else [],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
            )
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in RETRYABLE_CODES:
                raise RetryableError(str(e)) from e
            raise
        parts = resp["output"]["message"]["content"]
        text = "".join(p.get("text", "") for p in parts)
        usage = resp.get("usage", {})
        return ModelResponse(text, usage.get("inputTokens", 0), usage.get("outputTokens", 0))


def load_prices(path: str | Path = "prices.yaml") -> dict[str, dict[str, float]]:
    p = Path(path)
    return yaml.safe_load(p.read_text()) or {} if p.exists() else {}


def cost_usd(
    prices: dict[str, dict[str, float]], model: str, input_tokens: int, output_tokens: int
) -> float | None:
    """Cost of one call, or None when the model has no price entry."""
    for key, price in prices.items():
        if key == model or model.endswith(key):
            return (
                input_tokens * price["input_per_1m"] + output_tokens * price["output_per_1m"]
            ) / 1_000_000
    return None
