"""Programmatic phenotype redaction for the PMC-Patients 5k sample.

Produces `cases_curated.parquet` from `sample.parquet` with three added columns:
  - narrative_full: original 'patient' text, unchanged
  - explicit_mentions: JSON string mapping phenotype_id -> [{text, start, end}]
  - narrative_redacted: same text with every phenotype mention replaced by [PHENOTYPE_MASKED]

Used by the two-experiment LLM benchmark: (a) full text vs (b) redacted text;
gap = clinical-reasoning vs text-extraction capability.

Usage:
  python -m src.redact_cases
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

PHENOTYPE_KEYWORDS: dict[str, list[str]] = {
    "t2dm": [
        "type 2 diabetes mellitus", "type 2 diabetes",
        "type II diabetes mellitus", "type II diabetes",
        "diabetes type 2", "diabetes type II",
        "T2DM", "T2D",
        "DM type 2", "DM type II",
        "DM2", "DM II",
        "non-insulin-dependent diabetes mellitus",
        "non insulin dependent diabetes mellitus",
        "non-insulin dependent diabetes",
        "NIDDM",
    ],
    "ckd": [
        "chronic kidney disease", "chronic renal disease",
        "chronic kidney failure", "chronic renal failure",
        "chronic kidney insufficiency", "chronic renal insufficiency",
        "end-stage renal disease", "end stage renal disease",
        "end-stage kidney disease", "end stage kidney disease",
        "dialysis-dependent CKD",
        "CKD", "CRF", "ESRD", "ESKD",
    ],
    "aki": [
        "acute kidney injury", "acute renal injury",
        "acute kidney failure", "acute renal failure",
        "AKI", "ARF",
    ],
    "heart_failure": [
        "congestive heart failure",
        "decompensated heart failure",
        "left ventricular failure",
        "cardiac failure",
        "heart failure with reduced ejection fraction",
        "heart failure with preserved ejection fraction",
        "heart failure",
        "HFrEF", "HFpEF", "CHF", "LVF",
        "HF",
    ],
    "hypertension": [
        "essential hypertension", "primary hypertension",
        "secondary hypertension", "systemic hypertension",
        "arterial hypertension",
        "hypertension", "hypertensive",
        "high blood pressure", "elevated blood pressure",
        "HTN",
    ],
    "obesity": [
        "morbid obesity", "morbidly obese",
        "severe obesity",
        "class I obesity", "class II obesity", "class III obesity",
        "obesity", "obese",
    ],
}

MASK = "[PHENOTYPE_MASKED]"


def build_regex(keywords: list[str]) -> re.Pattern:
    # Sort longest first so "type 2 diabetes mellitus" wins over "type 2 diabetes".
    sorted_kws = sorted(set(keywords), key=len, reverse=True)
    parts: list[str] = []
    for kw in sorted_kws:
        # Escape, then make whitespace flexible (handles line-wrap variants from XML extraction).
        escaped = re.escape(kw).replace(r"\ ", r"\s+")
        # (?<!\w) and (?!\w) act like \b but also work cleanly around digits/hyphens.
        parts.append(rf"(?<!\w){escaped}(?!\w)")
    return re.compile("|".join(parts), re.IGNORECASE)


PATTERNS: dict[str, re.Pattern] = {pid: build_regex(kws) for pid, kws in PHENOTYPE_KEYWORDS.items()}


def find_mentions(text: str) -> tuple[dict[str, list[dict]], list[tuple[int, int]]]:
    """Return (mentions_by_phenotype, merged_non_overlapping_spans_for_redaction)."""
    mentions: dict[str, list[dict]] = {pid: [] for pid in PHENOTYPE_KEYWORDS}
    all_spans: list[tuple[int, int]] = []
    for pid, pat in PATTERNS.items():
        for m in pat.finditer(text):
            mentions[pid].append({"text": m.group(0), "start": m.start(), "end": m.end()})
            all_spans.append((m.start(), m.end()))
    # Greedy left-to-right merge, preferring longer spans on overlap.
    all_spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    merged: list[tuple[int, int]] = []
    for start, end in all_spans:
        if not merged or start >= merged[-1][1]:
            merged.append((start, end))
        elif end > merged[-1][1]:
            # Overlapping but extends further — extend the existing span.
            merged[-1] = (merged[-1][0], end)
    return mentions, merged


def redact(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    out: list[str] = []
    cursor = 0
    for start, end in spans:
        out.append(text[cursor:start])
        out.append(MASK)
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, default=ROOT / "data" / "cache" / "sample.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "cache" / "cases_curated.parquet")
    args = ap.parse_args()

    t0 = time.time()
    df = pd.read_parquet(args.inp)
    n = len(df)
    print(f"Loaded {n:,} cases from {args.inp}")

    if "patient" not in df.columns:
        raise SystemExit(f"Expected column 'patient' missing. Columns: {df.columns.tolist()}")

    narrative_full: list[str] = []
    narrative_redacted: list[str] = []
    explicit_mentions_json: list[str] = []
    per_pheno_case_counts = {pid: 0 for pid in PHENOTYPE_KEYWORDS}
    total_redactions = 0

    for raw_text in df["patient"].fillna("").tolist():
        text = str(raw_text)
        mentions, spans = find_mentions(text)
        narrative_full.append(text)
        narrative_redacted.append(redact(text, spans))
        explicit_mentions_json.append(json.dumps(mentions, ensure_ascii=False))
        total_redactions += len(spans)
        for pid, hits in mentions.items():
            if hits:
                per_pheno_case_counts[pid] += 1

    out_df = df.copy()
    out_df["narrative_full"] = narrative_full
    out_df["narrative_redacted"] = narrative_redacted
    out_df["explicit_mentions"] = explicit_mentions_json
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out)
    elapsed = time.time() - t0

    print()
    print("==== Redaction summary ====")
    print(f"Total cases processed: {n}")
    for pid in PHENOTYPE_KEYWORDS:
        ncases = per_pheno_case_counts[pid]
        print(f"  {pid:<16s} mention rate: {ncases:5d}/{n}  ({100*ncases/n:5.1f}%)")
    print(f"Total redactions across all cases: {total_redactions:,}")
    print(f"Avg redactions per case: {total_redactions / n:.2f}")
    print(f"Total runtime: {elapsed:.1f}s")
    print(f"Wrote {args.out}")

    print()
    print("==== Sanity-check snippets (one per phenotype) ====")
    for pid in PHENOTYPE_KEYWORDS:
        for i in range(n):
            d = json.loads(explicit_mentions_json[i])
            if not d.get(pid):
                continue
            first = d[pid][0]
            s, e = first["start"], first["end"]
            win = 80
            local = narrative_full[i][max(0, s - win):e + win]
            local_red = local.replace(narrative_full[i][s:e], MASK, 1)
            print(f"\n--- {pid} | case idx {i} | hit='{narrative_full[i][s:e]}' ---")
            print(f"BEFORE: ...{local}...")
            print(f" AFTER: ...{local_red}...")
            break


if __name__ == "__main__":
    main()
