"""Score a floor predictions table vs the frontier consensus reference.

Conventions (RESULTS.md): join on patient_uid + phenotype; agreed cells only
(reference_label in {yes,no}); yes->1, no->0; metric = macro-F1 (mean per-phenotype F1)
plus precision/recall and FP/FN counts.

Usage (from repo root):
    python -m src.score_floor <preds.parquet> <pred_column>
where preds.parquet has columns patient_uid, phenotype, <pred_column> (0/1).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF_PATH = ROOT / "data" / "results" / "frontier_reference_consensus.parquet"
PHENOS = ["t2dm", "ckd", "aki", "heart_failure", "hypertension", "obesity"]


def load_reference() -> pd.DataFrame:
    ref = pd.read_parquet(REF_PATH)
    ref = ref[ref["reference_label"].isin(["yes", "no"])].copy()
    ref["y_true"] = (ref["reference_label"] == "yes").astype(int)
    return ref[["patient_uid", "phenotype", "y_true"]]


def score(preds: pd.DataFrame, pred_col: str, label: str = "") -> dict:
    ref = load_reference()
    m = ref.merge(preds[["patient_uid", "phenotype", pred_col]], on=["patient_uid", "phenotype"], how="left")
    assert m[pred_col].notna().all(), f"missing predictions for {m[pred_col].isna().sum()} agreed cells"
    m["y_pred"] = m[pred_col].astype(int)

    f1s = []
    rows = []
    for ph in PHENOS:
        sub = m[m["phenotype"] == ph]
        tp = int(((sub.y_true == 1) & (sub.y_pred == 1)).sum())
        fp = int(((sub.y_true == 0) & (sub.y_pred == 1)).sum())
        fn = int(((sub.y_true == 1) & (sub.y_pred == 0)).sum())
        tn = int(((sub.y_true == 0) & (sub.y_pred == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
        rows.append((ph, prec, rec, fp, fn, f1))

    tp = int(((m.y_true == 1) & (m.y_pred == 1)).sum())
    fp = int(((m.y_true == 0) & (m.y_pred == 1)).sum())
    fn = int(((m.y_true == 1) & (m.y_pred == 0)).sum())
    tn = int(((m.y_true == 0) & (m.y_pred == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    macro_f1 = sum(f1s) / len(f1s)

    print(f"=== {label} (n={len(m)} agreed cells) ===")
    print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"precision={prec:.3f} recall={rec:.3f} macro-F1={macro_f1:.3f}")
    print("per-phenotype  P / R  FP/FN  F1:")
    for ph, p, r, fpp, fnp, f1 in rows:
        print(f"  {ph:14s} {p:.2f}/{r:.2f}  {fpp:2d}/{fnp:2d}  F1={f1:.2f}")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "macro_f1": macro_f1, "merged": m}


if __name__ == "__main__":
    preds = pd.read_parquet(sys.argv[1])
    col = sys.argv[2] if len(sys.argv) > 2 else "pred"
    score(preds, col, label=sys.argv[1])
