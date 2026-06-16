"""Augment phenotype_synonyms.yaml with Grossman Liu Meta-Inventory abbreviations.

Source: Medical Abbreviation and Acronym Meta-Inventory v1.0.0 (Zenodo 4567594).
We filter the Meta-Inventory's (SF, LF) rows where the LF matches any MeSH
Entry Term (or the descriptor's display name) for each phenotype, and adopt the
SFs as additional concept-layer mention terms.

Output: configs/phenotype_synonyms.yaml restructured. Each entry_term becomes
a dict with `text` and `source` (mesh_entry_term | meta_inventory_2021 |
expert_curated). A `manual_clinical_modifiers` section is also written
per-phenotype with expert-curated terms to be signed off by the clinician
co-author.

Run from repo root:
    python -m src.augment_synonyms
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
SYNONYMS_YAML = ROOT / "configs" / "phenotype_synonyms.yaml"
META_CSV = ROOT / "data" / "raw" / "Metainventory_Version1.0.0.csv"


# Expert-curated clinical modifiers — to be signed off by clinician co-author.
# Each term will be tagged source=expert_curated in the YAML.
MANUAL_CLINICAL_MODIFIERS: dict[str, list[str | tuple[str, str]]] = {
    "t2dm": [
        "HbA1c >= 6.5",
        ("DM", "context-disambiguated required (can also mean dermatomyositis, diabetes mellitus type unknown)"),
    ],
    "ckd": [
        "CKD stage 3", "CKD stage 4", "CKD stage 5",
        "CKD3", "CKD4", "CKD5", "CKD5D",
        "on HD", "on PD", "dialysis-dependent",
    ],
    "aki": [
        "KDIGO stage 1", "KDIGO stage 2", "KDIGO stage 3",
        "AKIN", "RIFLE",
    ],
    "heart_failure": [
        "HFrEF", "HFpEF", "HFmrEF",
        "NYHA II", "NYHA III", "NYHA IV",
        "EF<40", "EF <40%",
        "reduced ejection fraction", "preserved ejection fraction",
    ],
    "hypertension": [
        "stage 1 HTN", "stage 2 HTN", "essential HTN",
        "systolic HTN", "diastolic HTN",
        "hypertensive urgency", "hypertensive emergency",
        "malignant HTN",
    ],
    "obesity": [
        "BMI >= 30", "BMI > 30", "BMI >=35", "BMI >=40",
        "class I obesity", "class II obesity", "class III obesity",
        "morbidly obese", "morbid obesity",
        "severely obese", "severe obesity",
        "abdominal obesity", "central obesity", "visceral obesity",
        "s/p RYGB", "s/p sleeve gastrectomy", "post-bariatric",
    ],
}


def normalize(s: str) -> str:
    """Lowercase, strip accents, remove punctuation, collapse whitespace."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    # Replace non-alnum with space; collapses hyphens / commas / parens identically
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def extract_existing_terms(phen_entry: dict) -> list[str]:
    """Return a flat list of term strings from either the old (flat list) or
    new (list of dicts with `text`) entry_terms representation."""
    raw = phen_entry.get("entry_terms") or []
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            t = item.get("text")
            if t:
                out.append(t)
        else:
            out.append(str(item))
    return out


def main() -> None:
    if not META_CSV.exists():
        print(f"ERROR: {META_CSV} not found. Download from Zenodo 4567594.", file=sys.stderr)
        sys.exit(1)

    syn = load_yaml(SYNONYMS_YAML)
    phenotypes = syn["phenotypes"]

    print(f"Loading {META_CSV.name} ...", flush=True)
    meta = pd.read_csv(META_CSV, sep="|", dtype=str, keep_default_na=False)
    print(f"  {len(meta):,} rows", flush=True)

    # Pre-compute normalized LF strings for fast lookup.
    # Fallback: if NormLF is empty (some UMLS rows), normalize the raw LF.
    meta["lf_match"] = meta["NormLF"].where(meta["NormLF"].str.strip() != "", meta["LF"])
    meta["lf_match_norm"] = meta["lf_match"].map(normalize)

    out_phenotypes: dict[str, dict] = {}
    per_phen_stats: dict[str, dict] = {}

    for pid, info in phenotypes.items():
        mesh_ui = info.get("mesh_ui")
        name = info.get("name")
        existing_terms = extract_existing_terms(info)

        # Targets to match against (normalized).
        targets = {normalize(t) for t in existing_terms if t}
        if name:
            targets.add(normalize(name))
        targets.discard("")

        # Match: any meta row whose normalized LF is in targets.
        hit_mask = meta["lf_match_norm"].isin(targets)
        hits = meta.loc[hit_mask, ["SF", "LF", "Source"]].copy()

        # Existing-terms set for dedupe (case-insensitive on raw text).
        existing_ci = {t.lower().strip() for t in existing_terms}
        sf_seen: set[str] = set()
        new_sfs: list[tuple[str, list[str]]] = []  # [(sf_text, contributing_sources)]
        for sf, _lf, src in hits.itertuples(index=False, name=None):
            sf = sf.strip()
            if not sf:
                continue
            # Drop single-character SFs — they catastrophically over-fire
            # (e.g. "H" for Hypertension would match initials, units, list
            # bullets). Two-char SFs like "DM", "OB" are kept; they're noisy
            # but the clinician audit can catch them.
            if len(sf) < 2:
                continue
            key = sf.lower()
            if key in existing_ci:
                continue
            if key in sf_seen:
                # accumulate sources for already-collected SF
                for i, (existing_sf, srcs) in enumerate(new_sfs):
                    if existing_sf.lower() == key:
                        if src and src not in srcs:
                            srcs.append(src)
                        break
                continue
            sf_seen.add(key)
            new_sfs.append((sf, [src] if src else []))

        # Build the new entry_terms list with per-term provenance.
        new_entry_terms: list[dict] = []
        for t in existing_terms:
            new_entry_terms.append({"text": t, "source": "mesh_entry_term"})
        for sf, srcs in new_sfs:
            entry: dict = {"text": sf, "source": "meta_inventory_2021"}
            if srcs:
                entry["meta_inventory_sources"] = sorted(set(srcs))
            new_entry_terms.append(entry)

        # Build the manual_clinical_modifiers list.
        manual: list[dict] = []
        for item in MANUAL_CLINICAL_MODIFIERS.get(pid, []):
            if isinstance(item, tuple):
                text, note = item
                manual.append({"text": text, "source": "expert_curated", "note": note})
            else:
                manual.append({"text": item, "source": "expert_curated"})

        out_phenotypes[pid] = {
            "mesh_ui": mesh_ui,
            "name": name,
            "entry_terms": new_entry_terms,
            "manual_clinical_modifiers": manual,
        }
        per_phen_stats[pid] = {
            "mesh": len(existing_terms),
            "meta_added": len(new_sfs),
            "manual_added": len(manual),
            "total_concept_terms": len(new_entry_terms) + len(manual),
            "meta_inventory_rows_matched": int(hit_mask.sum()),
        }

    out_yaml = {"phenotypes": out_phenotypes}
    SYNONYMS_YAML.write_text(
        yaml.safe_dump(out_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    print()
    print(f"Wrote {SYNONYMS_YAML}")
    print()
    print(f"{'phenotype':<16s} {'MeSH':>6s} {'Meta+':>7s} {'Manual+':>8s} {'Total':>6s} {'rows_matched':>14s}")
    for pid, stats in per_phen_stats.items():
        print(
            f"{pid:<16s} {stats['mesh']:>6d} {stats['meta_added']:>7d} "
            f"{stats['manual_added']:>8d} {stats['total_concept_terms']:>6d} "
            f"{stats['meta_inventory_rows_matched']:>14d}"
        )

    print()
    print("Sample new SF additions per phenotype (first 10 from Meta-Inventory):")
    for pid, info in out_phenotypes.items():
        meta_terms = [e["text"] for e in info["entry_terms"]
                      if e.get("source") == "meta_inventory_2021"]
        sample = meta_terms[:10]
        print(f"  {pid:<16s} ({len(meta_terms):>4d} total) -> {sample}")


if __name__ == "__main__":
    main()
