"""Merge the two frontier judges (Claude + GPT) into a consensus reference.

Consensus rule (PLAN.md sec. 3): the two judges agree on a cell -> that label is
the reference; they disagree -> the cell is a "hard case", reported separately,
NOT dropped. The Claude-vs-GPT agreement rate is the reliability signal that
stands in for "two clinicians converge".

Inputs : the two long parquets from frontier_reference.py (one per judge).
Outputs (-> data/results/):
  frontier_reference_consensus.parquet/.csv  one row per (case, phenotype) cell
  frontier_agreement.csv                     per-phenotype agreement + Cohen's kappa
  FRONTIER_REFERENCE_REPORT.md               human-readable provenance + summary
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PHENOTYPES = ["t2dm", "ckd", "aki", "heart_failure", "hypertension", "obesity"]
LABELS = ["yes", "no", "uncertain"]


def cohens_kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa for two raters over the LABELS categories."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = (a.values == b.values).mean()
    pe = 0.0
    for lab in LABELS:
        pe += (a.eq(lab).mean()) * (b.eq(lab).mean())
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--claude", type=Path,
                    default=Path("data/results/frontier_claude.parquet"))
    ap.add_argument("--codex", type=Path,
                    default=Path("data/results/frontier_codex.parquet"))
    ap.add_argument("--outdir", type=Path,
                    default=Path("data/results"))
    args = ap.parse_args()

    if not args.claude.exists():
        raise SystemExit(f"missing Claude judge parquet: {args.claude}")
    if not args.codex.exists():
        raise SystemExit(
            f"missing Codex judge parquet: {args.codex}\n"
            "Run the GPT arm first: python -m src.frontier_reference --judge codex ..."
        )

    c = pd.read_parquet(args.claude)
    g = pd.read_parquet(args.codex)
    key = ["patient_uid", "pmid", "phenotype"]
    c = c.rename(columns={"label": "claude_label", "evidence": "claude_evidence",
                          "error": "claude_error", "model_versions": "claude_models"})
    g = g.rename(columns={"label": "codex_label", "evidence": "codex_evidence",
                          "error": "codex_error", "model_versions": "codex_models"})
    m = c[key + ["claude_label", "claude_evidence", "claude_error", "claude_models"]].merge(
        g[key + ["codex_label", "codex_evidence", "codex_error", "codex_models"]],
        on=key, how="outer", indicator=True)

    only = m[m["_merge"] != "both"]
    if len(only):
        print(f"[warn] {len(only)} cells not present in both judges "
              f"(left_only={(m['_merge']=='left_only').sum()}, "
              f"right_only={(m['_merge']=='right_only').sum()})")

    both = m[m["_merge"] == "both"].copy()
    # A cell is usable only if neither judge errored on that case.
    both["usable"] = (both["claude_error"].fillna("") == "") & (both["codex_error"].fillna("") == "")
    both["agree"] = both["claude_label"] == both["codex_label"]
    both["reference_label"] = both.apply(
        lambda r: r["claude_label"] if (r["usable"] and r["agree"]) else "", axis=1)
    both["hard_case"] = both["usable"] & (~both["agree"])

    out = both[key + ["claude_label", "codex_label", "reference_label",
                      "hard_case", "usable", "claude_evidence", "codex_evidence",
                      "claude_error", "codex_error"]].sort_values(key)
    args.outdir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.outdir / "frontier_reference_consensus.parquet")
    out.to_csv(args.outdir / "frontier_reference_consensus.csv", index=False)

    # Per-phenotype agreement + kappa (usable cells only).
    rows = []
    u = both[both["usable"]]
    for p in ["__ALL__"] + PHENOTYPES:
        sub = u if p == "__ALL__" else u[u["phenotype"] == p]
        n = len(sub)
        agree = int(sub["agree"].sum())
        hard = int(sub["hard_case"].sum())
        kappa = cohens_kappa(sub["claude_label"], sub["codex_label"]) if n else float("nan")
        # Present/absent (binary) view: collapse yes/no/uncertain to yes vs not-yes.
        # This is what the paper's per-condition reliability table reports, since the
        # deployable call is ultimately binary; it differs from the three-category
        # kappa above because it does not penalize a yes/no-vs-uncertain split.
        cl_bin = sub["claude_label"].eq("yes")
        co_bin = sub["codex_label"].eq("yes")
        # Two-category Cohen's kappa on the present/absent call (yes vs not-yes).
        if n:
            po_b = (cl_bin.values == co_bin.values).mean()
            pc, pg = cl_bin.mean(), co_bin.mean()
            pe_b = pc * pg + (1 - pc) * (1 - pg)
            kappa_bin = 1.0 if pe_b >= 1.0 else (po_b - pe_b) / (1.0 - pe_b)
        else:
            kappa_bin = float("nan")
        n11 = int((cl_bin & co_bin).sum())          # both call positive
        n_disagree_pos = int((cl_bin ^ co_bin).sum())  # exactly one calls positive
        # Specific positive agreement = 2a / (2a + b + c).
        pos_agree = (2 * n11) / (2 * n11 + n_disagree_pos) if (2 * n11 + n_disagree_pos) else float("nan")
        rows.append({
            "phenotype": p, "n_usable": n,
            "agreement_rate": round(agree / n, 4) if n else float("nan"),
            "n_agree": agree, "n_hard_case": hard,
            "cohens_kappa": round(kappa, 4) if n else float("nan"),
            "cohens_kappa_binary": round(kappa_bin, 4) if n else float("nan"),
            "pos_agreement": round(pos_agree, 4) if n else float("nan"),
            "ref_yes": int((sub["reference_label"] == "yes").sum()),
            "ref_no": int((sub["reference_label"] == "no").sum()),
            "ref_uncertain": int((sub["reference_label"] == "uncertain").sum()),
        })
    agree_df = pd.DataFrame(rows)
    agree_df.to_csv(args.outdir / "frontier_agreement.csv", index=False)

    overall = agree_df[agree_df["phenotype"] == "__ALL__"].iloc[0]
    claude_models = sorted(set(",".join(c["claude_models"].dropna().astype(str)).split(",")) - {""})
    codex_models = sorted(set(",".join(g["codex_models"].dropna().astype(str)).split(",")) - {""})
    n_cases = both["patient_uid"].nunique()
    n_err_cells = int((~both["usable"]).sum())
    error_note = (
        "\n**Important:** some cells are unusable because at least one judge errored "
        "on that case. They are retained with `usable = false` and are excluded "
        "from agreement/kappa until the judge run is resumed.\n"
        if n_err_cells else ""
    )

    report = f"""# Frontier reference: provenance + cross-judge agreement

Generated: {datetime.now(timezone.utc).isoformat()}

## Mechanism
Two frontier vendors, run as bare single-turn adjudicators via their CLIs (no
paid API, PMC open data only). Both agree on a cell -> reference label; they
disagree -> "hard case", reported, not dropped (PLAN.md sec. 3 & 13).

## Provenance
- Claude judge models reported: {claude_models}
- Codex (GPT) judge models reported: {codex_models}
- Cases: {n_cases}  |  phenotypes: {len(PHENOTYPES)}  |  cells: {len(both)}
- Cells dropped from agreement (a judge errored on the case): {n_err_cells}
{error_note}

## Cross-frontier agreement (the reliability signal)
- Overall agreement rate: {overall['agreement_rate']:.1%} ({overall['n_agree']}/{overall['n_usable']} usable cells)
- Overall Cohen's kappa: {overall['cohens_kappa']}
- Hard cases (disagreements, reported separately): {overall['n_hard_case']}

Per-phenotype detail in `frontier_agreement.csv`. Consensus cells (with the
hard-case flag) in `frontier_reference_consensus.parquet`.

## How to use this reference
- Score the open-weights panel against `reference_label` on the agreed cells.
- Report hard-case cells separately as the frontier-disagreement risk map
  (PLAN.md sec. 15.D); do not silently drop them.
"""
    (args.outdir / "FRONTIER_REFERENCE_REPORT.md").write_text(report, encoding="utf-8")

    print(agree_df.to_string(index=False))
    print(f"\n[build_consensus] wrote consensus + agreement + report to {args.outdir}")


if __name__ == "__main__":
    main()
