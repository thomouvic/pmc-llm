"""Build a stratified 500-case subset of cases_curated.parquet for the benchmark.

Design:
  - 6 phenotypes; target ~50 positives per phenotype.
  - Fill remainder with cases that have NO explicit phenotype mentions
    (true negatives — important for measuring false-positive rate).
  - Dedupe: a case that's positive for >=2 phenotypes counts once, contributing
    to whichever phenotype's pool it lands in first (alphabetical order of pids
    for determinism).
  - Random seed = 42 throughout.

The full 5,000-case dataset stays at data/cache/cases_curated.parquet and is
still released on HuggingFace. The 500-case subset is the evaluation set.

Usage:
  python -m src.make_stratified_subset
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console

console = Console()


def _has_mentions(mentions_json: str, phenotype: str) -> bool:
    """Does this case have any explicit mention for `phenotype`?"""
    try:
        m = json.loads(mentions_json) if isinstance(mentions_json, str) else mentions_json or {}
    except json.JSONDecodeError:
        return False
    return bool(m.get(phenotype))


def _has_any_mention(mentions_json: str, phenotypes: list[str]) -> bool:
    try:
        m = json.loads(mentions_json) if isinstance(mentions_json, str) else mentions_json or {}
    except json.JSONDecodeError:
        return False
    return any(m.get(p) for p in phenotypes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/cache/cases_curated.parquet"))
    ap.add_argument("--out", type=Path, default=Path("data/cache/cases_curated_500.parquet"))
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--per-phenotype", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(args.src)
    console.print(f"Loaded {len(df):,} cases from {args.src}")
    if "explicit_mentions" not in df.columns:
        raise SystemExit("source parquet missing explicit_mentions column")

    # Discover phenotype ids from the first non-empty mentions dict.
    phenotypes: list[str] = []
    for v in df["explicit_mentions"].dropna():
        try:
            m = json.loads(v) if isinstance(v, str) else v
            if isinstance(m, dict) and m:
                phenotypes = sorted(m.keys())
                break
        except json.JSONDecodeError:
            continue
    if not phenotypes:
        raise SystemExit("could not infer phenotype ids from explicit_mentions")
    console.print(f"Phenotypes: {phenotypes}")

    rng = np.random.default_rng(args.seed)
    picked_idx: set[int] = set()
    per_pheno_picked: dict[str, list[int]] = {p: [] for p in phenotypes}

    # Phase 1: per-phenotype positives (~per_phenotype each), deterministic order
    for p in phenotypes:
        candidates = df.index[df["explicit_mentions"].apply(
            lambda v, p=p: _has_mentions(v, p)
        )].tolist()
        # Exclude already-picked
        candidates = [i for i in candidates if i not in picked_idx]
        rng.shuffle(candidates)
        keep = candidates[: args.per_phenotype]
        per_pheno_picked[p] = keep
        picked_idx.update(keep)
        console.print(f"  {p}: {len(keep)} positives picked (of {len(candidates)} available)")

    # Phase 2: true-negative fill — cases with NO mention for any phenotype.
    remainder = args.target - len(picked_idx)
    console.print(f"After positives: {len(picked_idx)} picked, {remainder} slots left for true negatives")
    if remainder > 0:
        neg_candidates = df.index[~df["explicit_mentions"].apply(
            lambda v, ph=phenotypes: _has_any_mention(v, ph)
        )].tolist()
        neg_candidates = [i for i in neg_candidates if i not in picked_idx]
        rng.shuffle(neg_candidates)
        neg_pick = neg_candidates[:remainder]
        picked_idx.update(neg_pick)
        console.print(f"  negatives: {len(neg_pick)} picked (of {len(neg_candidates)} available)")

    # If still short (very unlikely on PMC), top up from any remaining cases.
    if len(picked_idx) < args.target:
        leftover = [i for i in df.index if i not in picked_idx]
        rng.shuffle(leftover)
        top_up = leftover[: args.target - len(picked_idx)]
        picked_idx.update(top_up)
        console.print(f"  topped up with {len(top_up)} extra cases")

    sub = df.loc[sorted(picked_idx)].reset_index(drop=True)
    sub.to_parquet(args.out)
    console.print(f"\n[green]Wrote[/] {args.out}  ({len(sub)} cases)")

    # Report: per-phenotype positive count in the FINAL subset (deduped).
    positives_in_subset = Counter()
    for v in sub["explicit_mentions"]:
        try:
            m = json.loads(v) if isinstance(v, str) else v or {}
        except json.JSONDecodeError:
            m = {}
        for p in phenotypes:
            if m.get(p):
                positives_in_subset[p] += 1
    n_no_mention = sum(
        1 for v in sub["explicit_mentions"]
        if not _has_any_mention(v, phenotypes)
    )
    console.print("\n=== Per-phenotype positive count in subset ===")
    for p in phenotypes:
        console.print(f"  {p:<20} {positives_in_subset[p]}")
    console.print(f"  cases with NO mention: {n_no_mention}")
    console.print(f"  total cases: {len(sub)}")


if __name__ == "__main__":
    main()
