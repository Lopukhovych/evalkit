"""evalkit command line. Subcommands are added as the modules land."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evalkit import dataset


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
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
