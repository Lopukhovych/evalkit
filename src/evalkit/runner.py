"""Run a target over cases: bounded concurrency, retries with backoff, a result cache."""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evalkit.model_config import RetryableError, cost_usd
from evalkit.models import Case, CaseResult, RunMeta, TargetResult, parse_output
from evalkit.scorers.exact import Scorer
from evalkit.targets import Target


class Cache:
    """File cache keyed by (model, prompt version, input), so re-runs are cheap."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(target: Target, case: Case) -> str:
        payload = json.dumps(
            [target.model, target.prompt_version, case.input.model_dump()], sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> TargetResult | None:
        path = self.dir / f"{key}.json"
        if not path.exists():
            return None
        result = TargetResult.model_validate_json(path.read_text())
        result.cached = True
        return result

    def put(self, key: str, result: TargetResult) -> None:
        (self.dir / f"{key}.json").write_text(result.model_dump_json())


def call_with_retries(
    target: Target,
    case: Case,
    retries: int,
    backoff: float,
    sleep: Callable[[float], None] = time.sleep,
) -> TargetResult:
    """Call the target; retry transient errors with exponential backoff and jitter."""
    for attempt in range(retries + 1):
        try:
            return target(case)
        except RetryableError as e:
            if attempt == retries:
                return TargetResult(error=f"retries exhausted: {e}")
            sleep(backoff * 2**attempt * (1 + random.random() * 0.25))
        except Exception as e:  # a failing case is a result, not a crash
            return TargetResult(error=f"{type(e).__name__}: {e}")
    return TargetResult(error="unreachable")


def run_cases(
    cases: Sequence[Case],
    target: Target,
    scorers: dict[str, Scorer],
    *,
    concurrency: int = 8,
    retries: int = 3,
    backoff: float = 1.0,
    cache: Cache | None = None,
    prices: dict[str, dict[str, float]] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[CaseResult]:
    def one(case: Case) -> CaseResult:
        key = Cache.key(target, case) if cache else ""
        result = cache.get(key) if cache else None
        if result is None:
            result = call_with_retries(target, case, retries, backoff, sleep)
            if cache and not result.error:
                cache.put(key, result)
        output = parse_output(result.raw) if not result.error else parse_output("")
        scores = {name: fn(case, output) for name, fn in scorers.items()}
        return CaseResult(
            case_id=case.id,
            split=case.split,
            tags=case.tags,
            output=output,
            scores=scores,
            latency_s=result.latency_s,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd=cost_usd(
                prices or {}, target.model, result.input_tokens, result.output_tokens
            ),
            error=result.error,
            cached=result.cached,
        )

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(one, cases))  # map keeps the input order


def write_run(results: Sequence[CaseResult], meta: RunMeta, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{meta.run_id}.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in results))
    (out / f"{meta.run_id}.meta.json").write_text(
        json.dumps(meta.model_dump(), indent=2, sort_keys=True) + "\n"
    )
    return path


def load_run(path: str | Path) -> tuple[list[CaseResult], RunMeta | None]:
    p = Path(path)
    results = [
        CaseResult.model_validate_json(line) for line in p.read_text().splitlines() if line.strip()
    ]
    meta_path = p.with_suffix(".meta.json")
    meta = RunMeta.model_validate_json(meta_path.read_text()) if meta_path.exists() else None
    return results, meta
