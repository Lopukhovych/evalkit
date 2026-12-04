"""evalkit command line. Subcommands are added as the modules land."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

from evalkit import calibration, crossvendor, dataset, gate, online, report, review, tracking
from evalkit.model_config import BedrockClient, load_env, load_prices, resolve_model
from evalkit.models import Case, RunMeta
from evalkit.runner import Cache, load_run, run_cases, write_run
from evalkit.scorers import judge as judge_mod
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
        if args.max_cases and len(picked) > args.max_cases:
            keep = set(random.Random(args.seed).sample(range(len(picked)), args.max_cases))
            picked = [p for i, p in enumerate(picked) if i in keep]
        n = review.write_queue(picked, _cases_by_id(args.dataset), args.out, blind=args.blind)
        print(f"{n} cases written to {args.out}; fill in the `label` column (pass or fail)")
    elif args.action == "import":
        n = review.import_labels(args.csv, args.reviewer, args.labels, args.run_id)
        print(f"{n} labels from {args.reviewer} appended to {args.labels}")
    else:
        regression = args.out
        n = review.promote_failures(args.labels, _cases_by_id(args.dataset), regression)
        print(f"{n} confirmed failures added to {regression} (split dev, tag regression)")
    return 0


def _make_judge(args: argparse.Namespace) -> judge_mod.Judge:
    load_env()
    model_id = resolve_model(args.judge_model)
    return judge_mod.Judge(
        BedrockClient(),
        model_id,
        prices=load_prices(args.prices),
        cache_dir=args.cache_dir / "judge",
    )


def _judge(args: argparse.Namespace) -> int:
    results, meta = load_run(args.run)
    cases = _cases_by_id(args.dataset)
    missing = [r.case_id for r in results if r.case_id not in cases]
    if missing:
        print(f"{len(missing)} cases are not in {args.dataset}, e.g. {missing[0]}", file=sys.stderr)
        return 2
    sample = results[: args.limit] if args.limit else results
    judge = _make_judge(args)
    judge_mod.judge_run(judge, cases, sample, concurrency=args.concurrency)
    failed = [r for r in sample if "error" in r.scores[review.JUDGE].detail]
    if len(failed) > 0.05 * len(sample):
        print(
            f"{len(failed)} of {len(sample)} judge calls failed; nothing was written. "
            f"First error: {failed[0].scores[review.JUDGE].detail['error']}",
            file=sys.stderr,
        )
        return 2
    if args.limit:
        for r in sample[:5]:
            d = r.scores[review.JUDGE].detail
            print(f"{r.case_id}: {r.scores[review.JUDGE].value:.0f} {d.get('reason', '')}")
        print(
            f"dry run on {len(sample)} cases; nothing was written (drop --limit to score the run)"
        )
        return 0
    if meta is None:
        print("run has no meta.json; cannot update it", file=sys.stderr)
        return 2
    meta.judge_model = judge.model_id
    meta.judge_prompt_version = judge_mod.PROMPT_VERSION
    path = write_run(results, meta, args.run.parent)
    thresholds = gate.load_thresholds(args.thresholds) if args.thresholds.exists() else {}
    summary = report.summarize(results, thresholds)
    path.with_suffix(".md").write_text(report.render_markdown(summary, meta))
    cost = sum(r.scores[review.JUDGE].detail.get("judge_cost_usd", 0.0) for r in results)
    calls = sum(r.scores[review.JUDGE].detail.get("source") == "judge" for r in results)
    low = sum(bool(r.scores[review.JUDGE].detail.get("low_confidence")) for r in results)
    errs = sum("error" in r.scores[review.JUDGE].detail for r in results)
    m = summary["metrics"][review.JUDGE]
    print(
        f"{review.JUDGE}: {m['mean']:.3f} (95% CI {m['ci_lo']:.3f} to {m['ci_hi']:.3f}), "
        f"{calls} judge calls, {low} low confidence, {errs} errors, judge cost ${cost:.4f}"
    )
    print(f"updated {path} and {path.with_suffix('.md')}")
    return 0


def _judge_pair(args: argparse.Namespace) -> int:
    (a, meta_a), (b, meta_b) = load_run(args.run_a), load_run(args.run_b)
    cases = _cases_by_id(args.dataset)
    judge = _make_judge(args)
    res = judge_mod.judge_pairs(judge, cases, a, b, concurrency=args.concurrency)
    name_a = meta_a.run_id if meta_a else args.run_a.stem
    name_b = meta_b.run_id if meta_b else args.run_b.stem
    print(judge_mod.render_pairwise(res, name_a, name_b, judge.model_id))
    return 0


def _cross_vendor(args: argparse.Namespace) -> int:
    load_env()
    cases = _load_cases(args.dataset, args.split, args.limit)
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 2
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    prices = load_prices(args.prices)
    client = BedrockClient()
    cache = None if args.no_cache else Cache(args.cache_dir)
    runs = crossvendor.run_models(
        cases,
        str(args.target),
        models,
        client,
        env=dict(os.environ),
        prices=prices,
        cache=cache,
        concurrency=args.concurrency,
    )
    manifest_path = args.dataset.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = {
        "created_at": stamp,
        "split": args.split,
        "dataset_sha256": manifest.get("sha256"),
        "dataset_version": (manifest.get("ai_rag_data") or {}).get("dataset_version"),
    }
    judge = None
    if args.judge:
        args.judge_model = args.judge_model or "STRONG_MODEL"
        judge = _make_judge(args)
        by_id = {c.id: c for c in cases}
    thresholds = gate.load_thresholds(args.thresholds) if args.thresholds.exists() else {}
    rows = []
    for _, target, results in runs:
        if judge:
            judge_mod.judge_run(judge, by_id, results, concurrency=args.concurrency)
        meta = crossvendor.meta_for(f"xv_{crossvendor.slug(target.model)}", target, results, base)
        if judge:
            meta.judge_model, meta.judge_prompt_version = judge.model_id, judge_mod.PROMPT_VERSION
        path = write_run(results, meta, args.out_dir)
        summary = report.summarize(results, thresholds)
        path.with_suffix(".md").write_text(report.render_markdown(summary, meta))
        rows.append((target.model, summary))
    table = crossvendor.render_table(
        rows, args.split, Path(args.target).stem, judge.model_id if judge else None
    )
    (args.out_dir / "cross_vendor.md").write_text(table)
    print(table)
    print(f"wrote {args.out_dir / 'cross_vendor.md'} and one run file per model")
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
    q.add_argument("--blind", action="store_true", help="leave the judge columns empty")
    q.add_argument("--max-cases", type=int, default=None, help="random subsample of the queue")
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

    jd = sub.add_parser("judge", help="add judge_correctness scores to an existing run")
    jd.add_argument("--run", type=Path, required=True)
    jd.add_argument("--judge-model", default="STRONG_MODEL")
    jd.add_argument("--dataset", type=Path, default=Path("datasets/grounded_qa.jsonl"))
    jd.add_argument("--limit", type=int, default=None)
    jd.add_argument("--concurrency", type=int, default=4)
    jd.add_argument("--cache-dir", type=Path, default=Path(".evalcache"))
    jd.add_argument("--prices", type=Path, default=Path("prices.yaml"))
    jd.add_argument("--thresholds", type=Path, default=Path("thresholds.yaml"))
    jd.set_defaults(func=_judge)

    jp = sub.add_parser("judge-pair", help="pairwise judge of two runs, both orders")
    jp.add_argument("run_a", type=Path)
    jp.add_argument("run_b", type=Path)
    jp.add_argument("--judge-model", default="STRONG_MODEL")
    jp.add_argument("--dataset", type=Path, default=Path("datasets/grounded_qa.jsonl"))
    jp.add_argument("--concurrency", type=int, default=4)
    jp.add_argument("--cache-dir", type=Path, default=Path(".evalcache"))
    jp.add_argument("--prices", type=Path, default=Path("prices.yaml"))
    jp.set_defaults(func=_judge_pair)

    xv = sub.add_parser("cross-vendor", help="same prompt on several Bedrock models")
    xv.add_argument("--target", type=Path, required=True, help="prompt YAML")
    xv.add_argument(
        "--models", required=True, help="comma-separated tier names or inference profile IDs"
    )
    xv.add_argument("--split", choices=["dev", "heldout", "all"], default="heldout")
    xv.add_argument("--dataset", type=Path, default=Path("datasets/grounded_qa.jsonl"))
    xv.add_argument("--limit", type=int, default=None)
    xv.add_argument("--concurrency", type=int, default=4)
    xv.add_argument("--no-cache", action="store_true")
    xv.add_argument("--cache-dir", type=Path, default=Path(".evalcache"))
    xv.add_argument("--out-dir", type=Path, default=Path("results"))
    xv.add_argument("--prices", type=Path, default=Path("prices.yaml"))
    xv.add_argument("--thresholds", type=Path, default=Path("thresholds.yaml"))
    xv.add_argument("--judge", action="store_true", help="also add judge_correctness scores")
    xv.add_argument("--judge-model", default=None)
    xv.set_defaults(func=_cross_vendor)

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
