"""Shared concept layer for the keyword floor — IDENTICAL to src/verifier.py.

Loads the exact phenotype terms (MeSH entry_terms + manual_clinical_modifiers) from
configs/phenotype_synonyms.yaml and builds the same longest-first, word-boundary,
whitespace-flexible regex per phenotype. Pure-python + pyyaml only, so it can run in
either the system env (naive floor / scoring) or the disposable medspaCy venv.

Do NOT change the term list or the regex construction here — the whole point of the
ConText experiment is to hold the concept layer fixed and vary only negation/context.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

# Phenotype id order (mirrors configs/phenotypes.yaml).
PHENOTYPE_IDS = ["t2dm", "ckd", "aki", "heart_failure", "hypertension", "obesity"]


def _coerce_term(item, default_source: str = "mesh_entry_term") -> tuple[str, str]:
    """Accept either a plain string or a {text, source} dict; return (text, source)."""
    if isinstance(item, dict):
        text = (item.get("text") or "").strip()
        src = (item.get("source") or default_source).strip() or default_source
        return text, src
    return (str(item).strip(), default_source)


def _build_mention_regex(terms: list[str]) -> re.Pattern:
    """Word-boundary regex over a phenotype's synonym list (identical to verifier.py)."""
    if not terms:
        return re.compile(r"(?!x)x")  # matches nothing
    uniq_sorted = sorted({t for t in terms if t}, key=len, reverse=True)
    parts: list[str] = []
    for kw in uniq_sorted:
        escaped = re.escape(kw).replace(r"\ ", r"\s+")
        parts.append(rf"(?<!\w){escaped}(?!\w)")
    return re.compile("|".join(parts), re.IGNORECASE)


def load_concept_terms(synonyms_path: Path) -> dict[str, list[str]]:
    """Return {phenotype_id: [terms...]} exactly as verifier.py would build it."""
    synonyms_yaml = yaml.safe_load(Path(synonyms_path).read_text(encoding="utf-8"))
    blocks = (synonyms_yaml or {}).get("phenotypes", {})
    out: dict[str, list[str]] = {}
    for pid in PHENOTYPE_IDS:
        ph_block = blocks.get(pid) or {}
        terms: list[str] = []
        for item in (ph_block.get("entry_terms") or []):
            text, _ = _coerce_term(item, default_source="mesh_entry_term")
            if text:
                terms.append(text)
        for item in (ph_block.get("manual_clinical_modifiers") or []):
            text, _ = _coerce_term(item, default_source="expert_curated")
            if text:
                terms.append(text)
        out[pid] = terms
    return out


def build_concept_regex(synonyms_path: Path) -> dict[str, re.Pattern]:
    """Return {phenotype_id: compiled regex} — the floor's concept matcher."""
    return {pid: _build_mention_regex(terms) for pid, terms in load_concept_terms(synonyms_path).items()}
