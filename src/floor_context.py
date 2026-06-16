"""Validated-clinical-negation keyword floor: medspaCy ConText over the fixed concept layer.

Concept layer is IDENTICAL to verifier.py (same MeSH entry_terms + manual modifiers, same
longest-first word-boundary regex). We inject each regex mention as a spaCy entity, then let
medspaCy's validated ConText algorithm classify it as negated / family / hypothetical /
historical / uncertain. The ONLY thing that changes vs the naive floor is assertion status.

Positivity rule (headline `pred`): a (case, phenotype) is positive iff it has >=1 mention
that is ASSERTED = not negated AND not family-history AND not hypothetical. Historical and
uncertain mentions still count as present (the patient has/may have the condition).
We also store `pred_neg_only` (>=1 non-negated mention, the literal negation-only rule) and
`pred_naive` (>=1 mention, no context) for direct comparison.

Run inside the disposable medspaCy venv. Writes floor_context_preds.parquet.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import spacy

from src.floor_concept import build_concept_regex, PHENOTYPE_IDS

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "configs" / "phenotype_synonyms.yaml"
CASES = ROOT / "data" / "cache" / "cases_curated_500.parquet"
OUT = ROOT / "data" / "results" / "floor_context_preds.parquet"


def make_context(nlp):
    """Return a standalone ConText callable, tolerant of medspaCy version naming."""
    try:
        from medspacy.context import ConText
        return ConText(nlp)
    except Exception:
        from medspacy.context import ConTextComponent
        return ConTextComponent(nlp)


def nonoverlapping(spans):
    """spaCy ents must not overlap; greedily keep earliest, longest."""
    spans = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    out = []
    last_end = -1
    for s in spans:
        if s.start >= last_end:
            out.append(s)
            last_end = s.end
    return out


def main():
    import medspacy
    print("medspacy", medspacy.__version__, "| spacy", spacy.__version__)

    regex = build_concept_regex(SYN)
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    context = make_context(nlp)

    cases = pd.read_parquet(CASES)
    print(f"{len(cases)} cases")

    rows = []
    for i, c in enumerate(cases.itertuples(index=False)):
        text = getattr(c, "narrative_full") or ""
        doc = nlp(text)
        for pid in PHENOTYPE_IDS:
            spans = []
            for m in regex[pid].finditer(text):
                sp = doc.char_span(m.start(), m.end(), label=pid, alignment_mode="expand")
                if sp is not None:
                    spans.append(sp)
            spans = nonoverlapping(spans)

            n_mentions = len(spans)
            n_negated = n_family = n_hypothetical = n_historical = n_uncertain = 0
            n_affirmed = 0
            if spans:
                doc.ents = spans
                context(doc)
                for ent in doc.ents:
                    neg = bool(ent._.is_negated)
                    fam = bool(ent._.is_family)
                    hyp = bool(ent._.is_hypothetical)
                    his = bool(ent._.is_historical)
                    unc = bool(getattr(ent._, "is_uncertain", False))
                    n_negated += neg
                    n_family += fam
                    n_hypothetical += hyp
                    n_historical += his
                    n_uncertain += unc
                    if not (neg or fam or hyp):
                        n_affirmed += 1

            rows.append({
                "patient_uid": getattr(c, "patient_uid"),
                "pmid": getattr(c, "PMID"),
                "phenotype": pid,
                "n_mentions": n_mentions,
                "n_affirmed": n_affirmed,
                "n_negated": n_negated,
                "n_family": n_family,
                "n_hypothetical": n_hypothetical,
                "n_historical": n_historical,
                "n_uncertain": n_uncertain,
                "any_negated": int(n_negated > 0),
                "any_family": int(n_family > 0),
                "any_hypothetical": int(n_hypothetical > 0),
                "any_historical": int(n_historical > 0),
                "pred": int(n_affirmed > 0),
                "pred_neg_only": int((n_mentions - n_negated) > 0),
                "pred_naive": int(n_mentions > 0),
            })
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(cases)}")

    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}  ({len(df)} rows)")
    print(df[["pred_naive", "pred_neg_only", "pred"]].sum())


if __name__ == "__main__":
    main()
