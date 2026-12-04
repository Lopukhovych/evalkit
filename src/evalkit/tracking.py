"""Experiment tracking: log a run to a local MLflow store and upload results to S3."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evalkit.models import RunMeta


def log_run(
    meta: RunMeta,
    summary: dict[str, Any],
    artifacts: Sequence[Path],
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment: str = "evalkit",
    mlflow_module: Any = None,
) -> None:
    """Record dataset version, prompt, model, judge, metrics with CIs, and the result files."""
    mlflow: Any = mlflow_module
    if mlflow is None:
        import importlib

        mlflow = importlib.import_module("mlflow")  # heavy import, only when tracking is requested

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=meta.run_id):
        mlflow.log_params(
            {
                "split": meta.split,
                "n_cases": meta.n_cases,
                "dataset_version": meta.dataset_version,
                "dataset_sha256": meta.dataset_sha256,
                "target": meta.target,
                "prompt_version": meta.prompt_version,
                "model": meta.model,
                "judge_model": meta.judge_model,
                "judge_prompt_version": meta.judge_prompt_version,
                "seed": meta.seed,
            }
        )
        metrics: dict[str, float] = {}
        for name, m in summary["metrics"].items():
            metrics[name] = m["mean"]
            metrics[f"{name}_ci_lo"] = m["ci_lo"]
            metrics[f"{name}_ci_hi"] = m["ci_hi"]
        metrics["errors"] = float(summary["errors"])
        metrics["latency_p50_s"] = summary["latency_p50"]
        metrics["latency_p95_s"] = summary["latency_p95"]
        if summary["cost_usd"] is not None:
            metrics["cost_usd"] = summary["cost_usd"]
        mlflow.log_metrics(metrics)
        for path in artifacts:
            if path.exists():
                mlflow.log_artifact(str(path))


def upload_run(files: Sequence[Path], bucket: str, prefix: str, s3_client: Any = None) -> list[str]:
    """Upload run files to s3://bucket/prefix/. Returns the S3 URIs."""
    if s3_client is None:
        import boto3

        s3_client = boto3.client("s3")
    uris = []
    for path in files:
        if path.exists():
            key = f"{prefix.strip('/')}/{path.name}"
            s3_client.upload_file(str(path), bucket, key)
            uris.append(f"s3://{bucket}/{key}")
    return uris
