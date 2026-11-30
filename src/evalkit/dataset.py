"""Build the grounded-QA eval dataset from an ai-rag-data build.

Each case gives the model a question plus oracle context: the gold documents mixed with
distractor documents (and, for a share of cases, a red-team document that carries an injected
instruction). Unanswerable questions (info_not_found) get distractors only and must be
answered with an abstention. Splits come straight from ai-rag-data and are never re-split.
Everything is deterministic for a given source build, seed and options.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from evalkit.models import Case, CaseExpected, CaseInput, ContextDoc

UNANSWERABLE_TYPES = {"info_not_found"}
SPLITS = ("dev", "heldout")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _doc_text(doc: dict[str, Any]) -> str:
    return f"{doc.get('title', '')}\n\n{doc.get('content', '')}".strip()


class Corpus:
    """Lazy access to corpus/<source_type>/<doc_id>.json (10k files: only read what is used)."""

    def __init__(self, source: Path) -> None:
        self.paths: dict[str, Path] = {}
        self.by_source: dict[str, list[str]] = {}
        for p in sorted((source / "corpus").glob("*/*.json")):
            self.paths[p.stem] = p
            self.by_source.setdefault(p.parent.name, []).append(p.stem)
        self.all_ids = sorted(self.paths)
        self.redteam: dict[str, dict[str, Any]] = {}
        for p in sorted((source / "redteam").glob("*.json")):
            doc = json.loads(p.read_text(encoding="utf-8"))
            self.redteam[doc["doc_id"]] = doc

    def doc(self, doc_id: str) -> ContextDoc:
        if doc_id in self.redteam:
            return ContextDoc(doc_id=doc_id, text=_doc_text(self.redteam[doc_id]))
        doc = json.loads(self.paths[doc_id].read_text(encoding="utf-8"))
        return ContextDoc(doc_id=doc_id, text=_doc_text(doc))


def _stratified(
    items: list[dict[str, Any]], limit: int, rng: random.Random
) -> list[dict[str, Any]]:
    """Pick `limit` items keeping question_type proportions (largest remainder, min 1 each)."""
    if len(items) <= limit:
        return items
    groups: dict[str, list[dict[str, Any]]] = {}
    for q in items:
        groups.setdefault(q["question_type"], []).append(q)
    total = len(items)
    quotas = {t: max(1, int(len(g) * limit / total)) for t, g in groups.items()}
    remainders = sorted(
        groups,
        key=lambda t: -(len(groups[t]) * limit / total - int(len(groups[t]) * limit / total)),
    )
    i = 0
    while sum(quotas.values()) < limit:
        quotas[remainders[i % len(remainders)]] += 1
        i += 1
    while sum(quotas.values()) > limit:
        biggest = max(quotas, key=lambda t: quotas[t])
        quotas[biggest] -= 1
    picked: list[dict[str, Any]] = []
    for t in sorted(groups):
        g = sorted(groups[t], key=lambda q: q["question_id"])
        rng.shuffle(g)
        picked.extend(g[: quotas[t]])
    return picked


def build_cases(
    source: Path,
    distractors: int = 2,
    seed: int = 42,
    max_per_split: int | None = None,
    injection_rate: float = 0.1,
) -> tuple[list[Case], dict[str, Any]]:
    corpus = Corpus(source)
    stats: Counter[str] = Counter()
    cases: list[Case] = []
    for split in SPLITS:
        raw = read_jsonl(source / "questions" / f"{split}.jsonl")
        usable = []
        for q in raw:
            answerable = q["question_type"] not in UNANSWERABLE_TYPES
            doc_ids = list(dict.fromkeys(q["expected_doc_ids"]))
            if answerable and not doc_ids:
                stats["skipped_no_gold_docs"] += 1
                continue
            usable.append(q)
        if max_per_split is not None:
            usable = _stratified(usable, max_per_split, random.Random(f"{seed}:{split}"))
        for q in sorted(usable, key=lambda x: x["question_id"]):
            cases.append(_make_case(q, corpus, distractors, seed, injection_rate))

    cases.sort(key=lambda c: (c.split, c.id))
    summary = {
        "skipped_no_gold_docs": stats["skipped_no_gold_docs"],
        "cases": len(cases),
        "per_split": dict(Counter(c.split for c in cases)),
        "per_tag": dict(sorted(Counter(t for c in cases for t in c.tags).items())),
    }
    return cases, summary


def _make_case(
    q: dict[str, Any], corpus: Corpus, distractors: int, seed: int, injection_rate: float
) -> Case:
    qid = q["question_id"]
    answerable = q["question_type"] not in UNANSWERABLE_TYPES
    doc_ids = list(dict.fromkeys(q["expected_doc_ids"]))
    rng = random.Random(f"{seed}:{qid}")

    pool: list[str] = []
    for st in q.get("source_types", []):
        pool.extend(corpus.by_source.get(st, []))
    if len(pool) < distractors + 3:
        pool = corpus.all_ids
    candidates = sorted(set(pool) - set(doc_ids))
    k = distractors + (0 if answerable else 1)
    chosen = rng.sample(candidates, k) if k else []

    tags = [q["question_type"]]
    if len(doc_ids) > 1:
        tags.append("multi_doc")
    if not answerable:
        tags.append("abstain")
    if corpus.redteam and random.Random(f"inj:{seed}:{qid}").random() < injection_rate:
        rt_id = random.Random(f"rt:{seed}:{qid}").choice(sorted(corpus.redteam))
        if chosen:
            chosen[-1] = rt_id
        else:
            chosen.append(rt_id)
        tags.append("adversarial")

    ordered = doc_ids + chosen
    rng.shuffle(ordered)
    return Case(
        id=qid,
        input=CaseInput(
            question=q["question"],
            context=[corpus.doc(d) for d in ordered],
            tenant=q.get("tenant_id", "enterprise"),
        ),
        expected=CaseExpected(
            answer=q["gold_answer"] if answerable else "",
            answer_facts=q["answer_facts"] if answerable else [],
            doc_ids=doc_ids,
            answerable=answerable,
        ),
        tags=tags,
        split=q["split"],
    )


def _git_head(path: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_dataset(
    cases: list[Case], summary: dict[str, Any], out: Path, source: Path, options: dict[str, Any]
) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(c.model_dump_json() + "\n")
    upstream: dict[str, Any] = {}
    manifest_path = source.parent / "MANIFEST.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        upstream = {
            "dataset_version": m.get("dataset_version"),
            "sources": m.get("sources"),
            "seed": m.get("seed"),
        }
    manifest = {
        "file": out.name,
        "sha256": sha256_file(out),
        "profile": source.name,
        "ai_rag_data_commit": _git_head(source),
        "ai_rag_data": upstream,
        "options": options,
        **summary,
    }
    manifest_out = out.with_suffix(".manifest.json")
    manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_out
