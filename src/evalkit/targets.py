"""Targets: anything that turns a Case into a raw answer string.

A target is a callable `target(case) -> TargetResult`. Adapters: prompt + Bedrock model,
HTTP endpoint, Python callable, and two fakes for tests and pipeline checks. (AgentCore
runtime comes with Project 02.)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import yaml

from evalkit.model_config import ModelClient, resolve_model
from evalkit.models import Case, TargetResult


class Target(Protocol):
    name: str
    model: str
    prompt_version: str

    def __call__(self, case: Case) -> TargetResult: ...


def render_context(case: Case) -> str:
    return "\n\n".join(f"[doc_id: {d.doc_id}]\n{d.text}" for d in case.input.context)


class PromptModelTarget:
    """A prompt file plus a Bedrock model. The prompt YAML pins its own version."""

    def __init__(
        self, prompt_path: str | Path, client: ModelClient, env: dict[str, str] | None = None
    ) -> None:
        spec: dict[str, Any] = yaml.safe_load(Path(prompt_path).read_text())
        self.spec = spec
        self.client = client
        self.name = spec["name"]
        self.prompt_version = str(spec["version"])
        self.model = resolve_model(spec["model"], env)

    def __call__(self, case: Case) -> TargetResult:
        user = self.spec["user_template"].format(
            documents=render_context(case), question=case.input.question
        )
        start = time.perf_counter()
        resp = self.client.converse(
            self.model,
            self.spec.get("system", ""),
            user,
            int(self.spec.get("max_tokens", 600)),
            float(self.spec.get("temperature", 0.0)),
        )
        return TargetResult(
            raw=resp.text,
            latency_s=time.perf_counter() - start,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
        )


class CallableTarget:
    """Wrap a Python function `fn(case) -> str | dict` (for example Project 01's answer())."""

    def __init__(self, fn: Callable[[Case], Any], name: str = "callable", version: str = "0"):
        self.fn, self.name, self.model, self.prompt_version = fn, name, name, version

    def __call__(self, case: Case) -> TargetResult:
        start = time.perf_counter()
        out = self.fn(case)
        raw = out if isinstance(out, str) else json.dumps(out)
        return TargetResult(raw=raw, latency_s=time.perf_counter() - start)


class HttpTarget:
    """POST the case input as JSON; the response body must be the answer JSON."""

    def __init__(self, url: str, timeout: float = 60.0, name: str = "http") -> None:
        self.url, self.timeout, self.name = url, timeout, name
        self.model, self.prompt_version = url, "0"

    def __call__(self, case: Case) -> TargetResult:
        import httpx

        start = time.perf_counter()
        resp = httpx.post(self.url, json=case.input.model_dump(), timeout=self.timeout)
        resp.raise_for_status()
        return TargetResult(raw=resp.text, latency_s=time.perf_counter() - start)


class FakeTarget:
    """`oracle` answers every case perfectly; `abstain` always abstains. For pipeline checks."""

    def __init__(self, mode: str) -> None:
        if mode not in {"oracle", "abstain"}:
            raise SystemExit(f"unknown fake target {mode!r} (use fake:oracle or fake:abstain)")
        self.mode, self.name, self.model, self.prompt_version = mode, f"fake-{mode}", mode, "0"

    def __call__(self, case: Case) -> TargetResult:
        payload: dict[str, Any]
        if self.mode == "abstain" or not case.expected.answerable:
            payload = {"answer": None, "cited_doc_ids": [], "abstain": True}
        else:
            payload = {
                "answer": case.expected.answer,
                "cited_doc_ids": case.expected.doc_ids,
                "abstain": False,
            }
        return TargetResult(raw=json.dumps(payload), input_tokens=100, output_tokens=30)


def build_target(
    spec: str, client: ModelClient | None = None, env: dict[str, str] | None = None
) -> Target:
    """`fake:oracle`, `http://...`, or the path of a prompt YAML."""
    if spec.startswith("fake:"):
        return FakeTarget(spec.split(":", 1)[1])
    if spec.startswith(("http://", "https://")):
        return HttpTarget(spec)
    if client is None:
        from evalkit.model_config import BedrockClient

        client = BedrockClient()
    return PromptModelTarget(spec, client, env)
