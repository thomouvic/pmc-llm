"""Compare light-prompt (_full) vs harmonized-prompt (_harmonized) runs (R2.3).

Uses the EXACT scoring convention from src/figures.py:
  ref = frontier_reference_consensus, agreed cells (reference_label in {yes,no}),
        ref = (label == "yes");
  pred = present.lower()=="true" -> 1, "error" -> NaN (dropped), else -> 0;
  per-condition F1 on the inner join; macro-F1 = mean of the 6 per-condition F1s.

Prints a per-model light-vs-harmonized table (macro-F1 + delta), overall
precision/recall, and per-condition FP/FN for both prompts. Numbers are computed
from the parquets, never transcribed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results"
PHENOS = ["t2dm", "ckd", "aki", "heart_failure", "hypertension", "obesity"]

MODELS = {
    "meta-llama-llama-4-maverick": "Llama 4 Maverick",
    "openai-gpt-oss-120b": "gpt-oss-120b",
    "qwen-qwen-2.5-72b-instruct": "Qwen 2.5 72B",
    "meta-llama-llama-3.3-70b-instruct": "Llama 3.3 70B",
    "microsoft-phi-4": "Phi-4 14B",
    "meta-llama-llama-3.1-8b-instruct": "Llama 3.1 8B",
    "google-medgemma-4b-it": "MedGemma 4B",
}

ref = pd.read_parquet(RESULTS / "frontier_reference_consensus.parquet")
agreed = ref[ref.reference_label.isin(["yes", "no"])].copy()
agreed["ref"] = (agreed.reference_label == "yes").astype(int)
agreed = agreed[["patient_uid", "phenotype", "ref"]]


def binr(path: Path) -> pd.DataFrame:
    p = pd.read_parquet(path)[["patient_uid", "phenotype", "present"]].copy()
    p["pred"] = np.where(p.present.str.lower() == "true", 1.0,
                         np.where(p.present.str.lower() == "error", np.nan, 0.0))
    return p[["patient_uid", "phenotype", "pred"]]


def f1(tp, fp, fn):
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def score(preds: pd.DataFrame) -> dict:
    m = preds.merge(agreed, on=["patient_uid", "phenotype"])
    per_f1, per_fp, per_fn = {}, {}, {}
    TP = FP = FN = 0
    for ph in PHENOS:
        g = m[m.phenotype == ph]
        tp = int(((g.pred == 1) & (g.ref == 1)).sum())
        fp = int(((g.pred == 1) & (g.ref == 0)).sum())
        fn = int(((g.pred == 0) & (g.ref == 1)).sum())
        per_f1[ph] = f1(tp, fp, fn)
        per_fp[ph] = fp
        per_fn[ph] = fn
        TP += tp; FP += fp; FN += fn
    macro = float(np.mean([per_f1[p] for p in PHENOS]))
    prec = TP / (TP + FP) if (TP + FP) else 0.0
    rec = TP / (TP + FN) if (TP + FN) else 0.0
    n_err = int(preds.pred.isna().sum())
    n_scored = int(m.pred.notna().sum())
    return {"macro": macro, "precision": prec, "recall": rec, "TP": TP, "FP": FP, "FN": FN,
            "per_f1": per_f1, "per_fp": per_fp, "per_fn": per_fn,
            "n_err_cells": n_err, "n_scored_cells": n_scored}


def main() -> None:
    print(f"agreed cells (yes/no) = {len(agreed)}\n")
    print(f"{'Model':20s} {'light':>7s} {'harm':>7s} {'delta':>7s}  "
          f"{'P_l':>5s} {'R_l':>5s}  {'P_h':>5s} {'R_h':>5s}  {'err_l':>5s} {'err_h':>5s}")
    rows = []
    for slug, name in MODELS.items():
        lp = RESULTS / f"run_{slug}_full.parquet"
        hp = RESULTS / f"run_{slug}_harmonized.parquet"
        if not lp.exists() or not hp.exists():
            print(f"{name:20s}  MISSING (light={lp.exists()} harm={hp.exists()})")
            continue
        L = score(binr(lp))
        H = score(binr(hp))
        d = H["macro"] - L["macro"]
        print(f"{name:20s} {L['macro']:7.3f} {H['macro']:7.3f} {d:+7.3f}  "
              f"{L['precision']:5.2f} {L['recall']:5.2f}  {H['precision']:5.2f} {H['recall']:5.2f}  "
              f"{L['n_err_cells']:5d} {H['n_err_cells']:5d}")
        rows.append((slug, name, L, H))

    # per-condition FP/FN, edge-heavy focus
    for slug, name, L, H in rows:
        print(f"\n--- {name}: per-condition F1 (light->harm) | FP (l->h) | FN (l->h) ---")
        for ph in PHENOS:
            print(f"  {ph:14s} F1 {L['per_f1'][ph]:.2f}->{H['per_f1'][ph]:.2f}  "
                  f"FP {L['per_fp'][ph]:2d}->{H['per_fp'][ph]:2d}  "
                  f"FN {L['per_fn'][ph]:2d}->{H['per_fn'][ph]:2d}")

    if rows:
        mean_l = float(np.mean([L["macro"] for *_, L, _ in rows]))
        mean_h = float(np.mean([H["macro"] for *_, _, H in rows]))
        print(f"\nPanel mean macro-F1: light={mean_l:.3f}  harmonized={mean_h:.3f}  delta={mean_h-mean_l:+.3f}")


if __name__ == "__main__":
    main()
