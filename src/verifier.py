"""Deterministic verifier for PMC-Patients phenotype extraction.

Concept layer: case-insensitive word-boundary search of the phenotype's MeSH
                Entry Terms (NCBI-sourced, see fetch_mesh_synonyms.py) within
                the case narrative. Falls back to the keyword lists from
                redact_cases.py if the synonyms YAML is unavailable.

Evidence layer: numerical regex match against guideline thresholds (ADA, KDIGO,
                ESC, ACC/AHA, WHO) — unchanged from the previous design.

Three silver labels are reported per case x phenotype:
  - silver_strict  = concept AND evidence
  - silver_concept = concept alone        (DEFAULT for analyzer / leaderboard)
  - silver_lenient = concept OR evidence

The previous MeSH-headings-as-concept design (24% PMC coverage) is retired:
MeSH topical headings for the article do not reliably reflect comorbidities of
the patient described. Explicit narrative mention is a cleaner concept signal.

verify(case_text, article_mesh_ids=None) — article_mesh_ids is accepted for
backwards compatibility but ignored.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# Fallback synonym lists used only if phenotype_synonyms.yaml is missing.
# Identical to redact_cases.PHENOTYPE_KEYWORDS — kept in-module so verifier.py
# stays a clean import target without a cycle.
_FALLBACK_KEYWORDS: dict[str, list[str]] = {
    "t2dm": [
        "type 2 diabetes mellitus", "type 2 diabetes",
        "type II diabetes mellitus", "type II diabetes",
        "diabetes type 2", "diabetes type II",
        "T2DM", "T2D", "DM type 2", "DM type II", "DM2", "DM II",
        "non-insulin-dependent diabetes mellitus",
        "non insulin dependent diabetes mellitus",
        "non-insulin dependent diabetes", "NIDDM",
    ],
    "ckd": [
        "chronic kidney disease", "chronic renal disease",
        "chronic kidney failure", "chronic renal failure",
        "chronic kidney insufficiency", "chronic renal insufficiency",
        "end-stage renal disease", "end stage renal disease",
        "end-stage kidney disease", "end stage kidney disease",
        "dialysis-dependent CKD", "CKD", "CRF", "ESRD", "ESKD",
    ],
    "aki": [
        "acute kidney injury", "acute renal injury",
        "acute kidney failure", "acute renal failure", "AKI", "ARF",
    ],
    "heart_failure": [
        "congestive heart failure", "decompensated heart failure",
        "left ventricular failure", "cardiac failure",
        "heart failure with reduced ejection fraction",
        "heart failure with preserved ejection fraction",
        "heart failure", "HFrEF", "HFpEF", "CHF", "LVF", "HF",
    ],
    "hypertension": [
        "essential hypertension", "primary hypertension",
        "secondary hypertension", "systemic hypertension",
        "arterial hypertension", "hypertension", "hypertensive",
        "high blood pressure", "elevated blood pressure", "HTN",
    ],
    "obesity": [
        "morbid obesity", "morbidly obese", "severe obesity",
        "class I obesity", "class II obesity", "class III obesity",
        "obesity", "obese",
    ],
}


@dataclass
class VerifierResult:
    phenotype: str
    concept_match: bool
    evidence_match: bool
    extracted_values: dict[str, float]
    label: str  # legacy: present | concept-only | evidence-only | absent
    silver_strict: int   # 1 if concept AND evidence
    silver_concept: int  # 1 if concept (default leaderboard silver)
    silver_lenient: int  # 1 if concept OR evidence
    concept_source: str = "explicit_mention"  # "explicit_mention" | "fallback_keywords"
    matched_terms: list[str] = field(default_factory=list)


def _coerce_term(item, default_source: str = "mesh_entry_term") -> tuple[str, str]:
    """Accept either a plain string or a {text, source} dict; return (text, source)."""
    if isinstance(item, dict):
        text = (item.get("text") or "").strip()
        src = (item.get("source") or default_source).strip() or default_source
        return text, src
    return (str(item).strip(), default_source)


def _build_mention_regex(terms: list[str]) -> re.Pattern:
    """Word-boundary regex over a phenotype's synonym list.

    Longest-first ordering so multi-word terms win over their subwords.
    Whitespace is made flexible (handles line wraps from XML extraction).
    (?<!\w)...(?!\w) acts like \b but is well-defined around digits/hyphens.
    """
    if not terms:
        return re.compile(r"(?!x)x")  # matches nothing
    uniq_sorted = sorted({t for t in terms if t}, key=len, reverse=True)
    parts: list[str] = []
    for kw in uniq_sorted:
        escaped = re.escape(kw).replace(r"\ ", r"\s+")
        parts.append(rf"(?<!\w){escaped}(?!\w)")
    return re.compile("|".join(parts), re.IGNORECASE)


class PhenotypeVerifier:
    def __init__(
        self,
        config_path: Path,
        synonyms_path: Path | None = None,
    ) -> None:
        with Path(config_path).open(encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.phenotypes = self.config["phenotypes"]

        synonyms_yaml: dict | None = None
        if synonyms_path is None:
            synonyms_path = Path(config_path).parent / "phenotype_synonyms.yaml"
        synonyms_path = Path(synonyms_path)
        if synonyms_path.exists():
            try:
                synonyms_yaml = yaml.safe_load(synonyms_path.read_text(encoding="utf-8"))
            except Exception:
                synonyms_yaml = None

        self._concept_source: dict[str, str] = {}
        self._concept_terms: dict[str, list[str]] = {}
        self._concept_regex: dict[str, re.Pattern] = {}
        self._term_provenance: dict[str, dict[str, str]] = {}  # pid -> {lower(term): source}

        for p in self.phenotypes:
            pid = p["id"]
            terms: list[str] = []
            provenance: dict[str, str] = {}
            source = "fallback_keywords"
            ph_block = (synonyms_yaml or {}).get("phenotypes", {}).get(pid) if synonyms_yaml else None
            if ph_block:
                # entry_terms may be list[str] (legacy) or list[dict{text, source}] (augmented).
                for item in (ph_block.get("entry_terms") or []):
                    text, src = _coerce_term(item, default_source="mesh_entry_term")
                    if text:
                        terms.append(text)
                        provenance[text.lower()] = src
                # manual_clinical_modifiers are always list[dict{text, source}].
                for item in (ph_block.get("manual_clinical_modifiers") or []):
                    text, src = _coerce_term(item, default_source="expert_curated")
                    if text:
                        terms.append(text)
                        provenance[text.lower()] = src
                if terms:
                    source = "explicit_mention"
            if not terms:
                for kw in _FALLBACK_KEYWORDS.get(pid, []):
                    terms.append(kw)
                    provenance[kw.lower()] = "fallback_keywords"
            self._concept_source[pid] = source
            self._concept_terms[pid] = terms
            self._concept_regex[pid] = _build_mention_regex(terms)
            self._term_provenance[pid] = provenance

    @staticmethod
    def _extract_values(text: str, regex_map: dict[str, str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for name, pattern in regex_map.items():
            m = re.search(pattern, text)
            if m:
                try:
                    out[name] = float(m.group(1))
                except (ValueError, IndexError):
                    pass
        return out

    @staticmethod
    def _check_thresholds(p: dict[str, Any], values: dict[str, float]) -> bool:
        thresholds = p.get("evidence_thresholds", {}) or {}
        pid = p["id"]
        if pid == "t2dm":
            if values.get("hba1c", 0) >= thresholds.get("hba1c_percent", 6.5):
                return True
            if values.get("fasting_glucose", 0) >= thresholds.get("fasting_glucose_mgdl", 126):
                return True
            return False
        if pid == "ckd":
            return values.get("egfr", 999) < thresholds.get("egfr_ml_min", 60)
        if pid == "aki":
            return "creatinine" in values
        if pid == "heart_failure":
            lvef = values.get("lvef")
            if lvef is None:
                return False
            return lvef <= thresholds.get("hfref_lvef", 40) or lvef >= thresholds.get("hfpef_lvef", 50)
        if pid == "hypertension":
            return "bp" in values
        if pid == "obesity":
            return values.get("bmi", 0) >= thresholds.get("bmi", 30)
        return False

    def _find_mentions(self, pid: str, text: str) -> list[str]:
        pat = self._concept_regex.get(pid)
        if pat is None:
            return []
        return [m.group(0) for m in pat.finditer(text)]

    def verify(
        self,
        case_text: str,
        article_mesh_ids: set[str] | None = None,  # accepted but unused (backwards-compatible)
    ) -> list[VerifierResult]:
        results: list[VerifierResult] = []
        for p in self.phenotypes:
            pid = p["id"]
            matched = self._find_mentions(pid, case_text)
            concept_match = bool(matched)
            regex_map = p.get("evidence_regex", {}) or {}
            values = self._extract_values(case_text, regex_map)
            evidence_match = self._check_thresholds(p, values)

            if concept_match and evidence_match:
                label = "present"
            elif concept_match:
                label = "concept-only"
            elif evidence_match:
                label = "evidence-only"
            else:
                label = "absent"

            results.append(
                VerifierResult(
                    phenotype=pid,
                    concept_match=concept_match,
                    evidence_match=evidence_match,
                    extracted_values=values,
                    label=label,
                    silver_strict=1 if (concept_match and evidence_match) else 0,
                    silver_concept=1 if concept_match else 0,
                    silver_lenient=1 if (concept_match or evidence_match) else 0,
                    concept_source=self._concept_source.get(pid, "fallback_keywords"),
                    matched_terms=matched,
                )
            )
        return results
