"""evalkit command line. Subcommands are added as the modules land."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from evalkit import calibration, dataset, gate, online, report, review, tracking
from evalkit.model_config import load_env, load_prices
from evalkit.models import Case, RunMeta
from evalkit.runner import Cache, load_run, run_cases, write_run
from evalkit.scorers.exact import DETERMINISTIC
from evalkit.targets import build_target


def _dataset_build(args: argparse.Namespace) -> int:
    cases, summary = dataset.build_cases(
        args.source,
        distractors=args.distractors,
        seed=args.seed,
        max_per_split=args.max_per_split,
        injection_rate=args.injection_rate,
    )
    options = {
        "distractors": args.distractors,
        "seed": args.seed,
        "max_per_split": args.max_per_split,
        "injection_rate": args.injection_rate,
    }
    manifest = dataset.write_dataset(cases, summary, args.out, args.source, options)
    print(f"wrote {len(cases)} cases to {args.out} and {manifest}")
    print(
        "per split:",
        summary["per_split"],
        "| skipped (no gold docs):",
        summary["skipped_no_gold_docs"],
    )
    return 0


def _load_cases(path: Path, split: str, limit: int | None) -> list[Case]:
    cases = [Case.model_validate_json(x) for x in path.read_text().splitlines() if x.strip()]
    if split != "all":
        cases = [c for c in cases if c.split == split]
    return cases[:limit] if limit else cases


def _run(args: argparse.Namespace) -> int:
    load_env()
    cases = _load_cases(args.dataset, args.split, args.limit)
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 2
    target = build_target(args.target)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = args.run_id or f"{target.name}_{target.prompt_version}_{args.split}_{stamp}"
    manifest_path = args.dataset.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    meta = RunMeta(
        run_id=run_id,
        created_at=stamp,
        split=args.split,
        n_cases=len(cases),
        dataset_sha256=manifest.get("sha256"),
        dataset_version=(manifest.get("ai_rag_data") or {}).get("dataset_version"),
        target=target.name,
        prompt_version=target.prompt_version,
        model=target.model,
        seed=args.seed,
    )
    cache = None if args.no_cache else Cache(args.cache_dir)
    results = run_cases(
        cases,
        target,
        DETERMINISTIC,
        concurrency=args.concurrency,
        cache=cache,
        prices=load_prices(args.prices),
    )
    path = write_run(results, meta, args.out_dir)
    thresholds = gate.load_thresholds(args.thresholds) if args.thresholds.exists() else {}
    summary = report.summarize(results, thresholds)
    text = report.render_markdown(summary, meta)
    path.with_suffix(".md").write_text(text)
    print(text)
    print(f"results: {path}")
    files = [path, path.with_suffix(".meta.json"), path.with_suffix(".md")]
    if args.mlflow:
        tracking.log_run(meta, summary, files, tracking_uri=args.mlflow_uri)
        print(f"logged to MLflow at {args.mlflow_uri}")
    if args.upload_to:
        bucket, _, prefix = args.upload_to.removeprefix("s3://").partition("/")
        for uri in tracking.upload_run(files, bucket, f"{prefix}/{run_id}"):
            print(f"uploaded {uri}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    (a, meta_a), (b, meta_b) = load_run(args.run_a), load_run(args.run_b)
    name_a = meta_a.run_id if meta_a else args.run_a.stem
    name_b = meta_b.run_id if meta_b else args.run_b.stem
    print(report.render_comparison(report.compare_runs(a, b), name_a, name_b))
    return 0


def _gate(args: argparse.Namespace) -> int:
    results, meta = load_run(args.run)
    thresholds = gate.load_thresholds(args.thresholds)
    summary = report.summarize(results, thresholds)
    if args.write_baseline:
        gate.write_baseline(summary, args.baseline, meta.run_id if meta else args.run.stem)
        print(f"baseline written to {args.baseline}")
        return 0
    passed, rows = gate.evaluate(summary, thresholds, gate.load_baseline(args.baseline))
    print(gate.render_rows(rows, passed))
    return 0 if passed else 1


def _cases_by_id(path: Path) -> dict[str, Case]:
    return {c.id: c for c in _load_cases(path, "all", None)}


def _review(args: argparse.Namespace) -> int:
    if args.action == "queue":
        results, _ = load_run(args.run)
        picked = review.select_for_review(results, args.pass_rate, args.seed)
        n = review.write_queue(picked, _cases_by_id(args.dataset), args.out)
        print(f"{n} cases written to {args.out}; fill in the `label` column (pass or fail)")
    elif args.action == "import":
        n = review.import_labels(args.csv, args.reviewer, args.labels, args.run_id)
        print(f"{n} labels from {args.reviewer} appended to {args.labels}")
    else:
        regression = args.out
        n = review.promote_failures(args.labels, _cases_by_id(args.dataset), regression)
        print(f"{n} confirmed failures added to {regression} (split dev, tag regression)")
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    results, _ = load_run(args.run)
    judge = {
        r.case_id: r.scores[review.JUDGE].value >= 0.5 for r in results if review.JUDGE in r.scores
    }
    human = calibration.load_human_labels(args.labels)
    try:
        result = calibration.agreement(judge, human)
    except ValueError as e:
        print(f"cannot calibrate: {e}", file=sys.stderr)
        return 2
    print(calibration.render(result, review.JUDGE))
    return 0


def _score_traces(args: argparse.Namespace) -> int:
    repo = args.repo or args.traces.rstrip("/").rsplit("/", 1)[-1].removesuffix(".jsonl")
    return online.run_online(
        args.traces,
        repo,
        since=args.since,
        sample=args.sample,
        threshold=args.threshold,
        publish=args.publish_metric,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evalkit")
    sub = p.add_subparsers(dest="command", required=True)

    ds = sub.add_parser("dataset", help="dataset commands").add_subparsers(
        dest="action", required=True
    )
    b = ds.add_parser("build", help="build grounded_qa.jsonl from an ai-rag-data build")
    b.add_argument("--source", type=Path, required=True, help="e.g. data/shared/build/mini")
    b.add_argument("--out", type=Path, default=Path("datasets/grounded_qa.jsonl"))
    b.add_argument("--distractors", type=int, default=2)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--max-per-split", type=int, default=None, help="stratified subsample")
    b.add_argument("--injection-rate", type=float, default=0.1)
    b.set_defaults(func=_dataset_build)

    r = sub.add_parser("run", help="run a target over a split and score it")
    r.add_argument("--target", required=True, help="prompt YAML, http URL, or fake:oracle")
    r.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    r.add_argument("--dataset", type=Path, default=Path("datasets/grounded_qa.jsonl"))
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--run-id", default=None)
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--no-cache", action="store_true")
    r.add_argument("--cache-dir", type=Path, default=Path(".evalcache"))
    r.add_argument("--out-dir", type=Path, default=Path("results"))
    r.add_argument("--prices", type=Path, default=Path("prices.yaml"))
    r.add_argument("--thresholds", type=Path, default=Path("thresholds.yaml"))
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--mlflow", action="store_true", help="log the run to MLflow")
    r.add_argument("--mlflow-uri", default="sqlite:///mlflow.db")
    r.add_argument("--upload-to", default=None, help="s3://bucket/prefix for the run files")
    r.set_defaults(func=_run)

    c = sub.add_parser("compare", help="compare two runs on their shared cases")
    c.add_argument("run_a", type=Path)
    c.add_argument("run_b", type=Path)
    c.set_defaults(func=_compare)

    g = sub.add_parser("gate", help="exit non-zero when a metric fails its threshold")
    g.add_argument("--run", type=Path, required=True)
    g.add_argument("--baseline", type=Path, default=Path("baseline.json"))
    g.add_argument("--thresholds", type=Path, default=Path("thresholds.yaml"))
    g.add_argument("--write-baseline", action="store_true")
    g.set_defaults(func=_gate)

    v = sub.add_parser("review", help="human spot checks").add_subparsers(
        dest="action", required=True
    )
    q = v.add_parser("queue", help="write a CSV review queue from a scored run")
    q.add_argument("--run", type=Path, required=True)
    q.add_argument("--out", type=Path, default=Path("review_queue.csv"))
    q.add_argument("--dataset", type=Path, default=Path("datasets/grounded_qa.jsonl"))
    q.add_argument("--pass-rate", type=float, default=0.07)
    q.add_argument("--seed", type=int, default=42)
    q.set_defaults(func=_review)
    i = v.add_parser("import", help="append labels from a filled-in queue CSV")
    i.add_argument("--csv", type=Path, default=Path("review_queue.csv"))
    i.add_argument("--reviewer", required=True)
    i.add_argument("--labels", type=Path, default=Path("datasets/human_labels.jsonl"))
    i.add_argument("--run-id", default=None)
    i.set_defaults(func=_review)
    pr = v.add_parser("promote", help="add confirmed failures to the regression set")
    pr.add_argument("--labels", type=Path, default=Path("datasets/human_labels.jsonl"))
    pr.add_argument("--dataset", type=Path, default=Path("datasets/grounded_qa.jsonl"))
    pr.add_argument("--out", type=Path, default=Path("datasets/regression.jsonl"))
    pr.set_defaults(func=_review)

    cal = sub.add_parser("calibrate", help="judge vs human agreement")
    cal.add_argument("--run", type=Path, required=True, help="a scored run with judge scores")
    cal.add_argument("--labels", type=Path, default=Path("datasets/human_labels.jsonl"))
    cal.set_defaults(func=_calibrate)

    st = sub.add_parser("score-traces", help="score production traces, publish to CloudWatch")
    st.add_argument("--traces", required=True, help="local file/dir or s3://bucket/prefix")
    st.add_argument("--repo", default=None)
    st.add_argument("--since", default="24h")
    st.add_argument("--sample", type=float, default=1.0)
    st.add_argument("--threshold", type=float, default=0.8)
    st.add_argument("--publish-metric", action="store_true")
    st.set_defaults(func=_score_traces)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
