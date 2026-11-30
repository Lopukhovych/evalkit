"""Thin entry point so `uv run python cli.py ...` works from the repo root."""

import sys

from evalkit.cli import main

if __name__ == "__main__":
    sys.exit(main())
