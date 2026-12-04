"""Online scoring: sample production traces, keep a score, publish it to CloudWatch.

Trace contract (one JSON object per line): `answer`, `cited_doc_ids`, `abstain`, and
`retrieved_doc_ids` (the documents the system had in context), or `raw` (the model's raw JSON).
There is no gold answer online, so the score is reference-free: the output parses, every citation
points at a retrieved document, and an answer cites at least one document or abstains.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from evalkit.models import Output, parse_output

NAMESPACE = "AiRag/OnlineQuality"
METRIC = "RollingScore"


def parse_duration(text: str) -> timedelta:
    m = re.fullmatch(r"(\d+)([mhd])", text.strip())
    if not m:
        raise ValueError(f"bad duration {text!r}; use 30m, 24h or 7d")
    n, unit = int(m.group(1)), m.group(2)
    return timedelta(**{{"m": "minutes", "h": "hours", "d": "days"}[unit]: n})


def score_trace(trace: dict[str, Any]) -> dict[str, float]:
    if "raw" in trace:
        out = parse_output(trace["raw"])
    else:
        out = Output(
            answer=trace.get("answer") or "",
            cited_doc_ids=list(trace.get("cited_doc_ids") or []),
            abstained=bool(trace.get("abstain")),
        )
    grounded = 1.0
    if "retrieved_doc_ids" in trace:
        retrieved = set(trace["retrieved_doc_ids"])
        grounded = float(all(c in retrieved for c in out.cited_doc_ids))
    parts = {
        "schema_valid": float(out.valid),
        "citations_grounded": grounded if out.valid else 0.0,
        "cited_when_answered": float(out.abstained or bool(out.cited_doc_ids))
        if out.valid
        else 0.0,
    }
    parts["score"] = sum(parts.values()) / 3
    return parts


def load_traces(
    source: str,
    since: timedelta | None = None,
    now: datetime | None = None,
    s3_client: Any = None,
) -> list[dict[str, Any]]:
    """Read JSONL traces from a local file or directory, or from s3://bucket/prefix."""
    now = now or datetime.now(UTC)
    cutoff = now - since if since else None
    lines: list[str] = []
    if source.startswith("s3://"):
        if s3_client is None:
            import boto3

            s3_client = boto3.client("s3")
        bucket, _, prefix = source[5:].partition("/")
        for page in s3_client.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=prefix
        ):
            for obj in page.get("Contents", []):
                if cutoff and obj["LastModified"] < cutoff:
                    continue
                body = s3_client.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read()
                lines += body.decode("utf-8").splitlines()
    else:
        path = Path(source)
        files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        for f in files:
            lines += f.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def rolling_score(
    traces: list[dict[str, Any]], sample: float = 1.0, seed: int = 42
) -> tuple[float | None, int]:
    """Mean trace score over a seeded random sample. Returns (score, traces scored)."""
    rng = random.Random(seed)
    scored = [score_trace(t)["score"] for t in traces if rng.random() < sample]
    return (sum(scored) / len(scored), len(scored)) if scored else (None, 0)


def publish_metric(
    score: float, repo: str, cloudwatch: Any = None, region: str | None = None
) -> None:
    if cloudwatch is None:
        import boto3

        cloudwatch = boto3.client("cloudwatch", region_name=region)
    cloudwatch.put_metric_data(
        Namespace=NAMESPACE,
        MetricData=[
            {
                "MetricName": METRIC,
                "Dimensions": [{"Name": "repo", "Value": repo}],
                "Value": score,
                "Unit": "None",
            }
        ],
    )


def run_online(
    source: str,
    repo: str,
    *,
    since: str = "24h",
    sample: float = 1.0,
    threshold: float = 0.8,
    publish: bool = False,
    seed: int = 42,
    s3_client: Any = None,
    cloudwatch: Any = None,
    log: Callable[[str], None] = print,
) -> int:
    """Exit code: 0 ok, 1 score below threshold, 2 no traces to score."""
    traces = load_traces(source, parse_duration(since), s3_client=s3_client)
    score, n = rolling_score(traces, sample, seed)
    if score is None:
        log(f"no traces to score in {source} (since {since}, sample {sample})")
        return 2
    log(f"repo {repo}: {n} traces scored, rolling score {score:.3f}, threshold {threshold}")
    if publish:
        publish_metric(score, repo, cloudwatch)
        log(f"published {NAMESPACE}/{METRIC} for repo={repo}")
    return 0 if score >= threshold else 1
