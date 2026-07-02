"""Case-level (cluster) bootstrap 95% CIs for macro-F1 against the frontier
reference, plus paired-difference tests for the two headline 'beats' claims.

Resamples the 500 cases with replacement (cluster bootstrap, respecting the
within-case correlation across the six phenotypes) and recomputes macro-F1 on the
agreed cells. Run from the repo root: python src/bootstrap_ci.py
"""
import numpy as np
import pandas as pd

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
SMALL = ["google-medgemma-4b-it", "meta-llama-llama-3.1-8b-instruct", "microsoft-phi-4"]
B = 2000
rng = np.random.default_rng(42)

ref = pd.read_parquet("data/results/frontier_reference_consensus.parquet")
a = ref[(~ref.hard_case) & (ref.usable)][["patient_uid", "phenotype", "reference_label"]].copy()
a["ref"] = (a.reference_label == "yes").astype(int)


def binr(slug):
    p = pd.read_parquet(f"data/results/run_{slug}_full.parquet")[["patient_uid", "phenotype", "present"]].copy()
    p[slug] = np.where(p.present.str.lower() == "true", 1.0,
                       np.where(p.present.str.lower() == "error", np.nan, 0.0))
    return p[["patient_uid", "phenotype", slug]]


for slug in MODELS:
    a = a.merge(binr(slug), on=["patient_uid", "phenotype"], how="left")
a["ensemble"] = (a[SMALL].sum(axis=1) >= 2).astype(float)   # majority vote, skipna (matches figures.py)

COLS = list(MODELS) + ["ensemble"]
NAMES = {**MODELS, "ensemble": "3-small ensemble"}

cases = a["patient_uid"].unique()
ncase = len(cases)
a["ci"] = a.patient_uid.map({c: i for i, c in enumerate(cases)})
a["pi"] = a.phenotype.map({p: i for i, p in enumerate(PHENOS)})


def indicators(col):
    """Per (phenotype, case) 0/1 indicator matrices [6, ncase] for tp/fp/fn."""
    pred, refv = a[col].values, a["ref"].values
    pis, cis = a["pi"].values, a["ci"].values
    valid = ~np.isnan(pred)
    tp, fp, fn = (np.zeros((6, ncase)) for _ in range(3))
    p1 = valid & (pred == 1)
    p0 = valid & (pred == 0)
    np.add.at(tp, (pis[p1 & (refv == 1)], cis[p1 & (refv == 1)]), 1)
    np.add.at(fp, (pis[p1 & (refv == 0)], cis[p1 & (refv == 0)]), 1)
    np.add.at(fn, (pis[p0 & (refv == 1)], cis[p0 & (refv == 1)]), 1)
    return tp, fp, fn


IND = {col: indicators(col) for col in COLS}


def macro_f1(col, w):
    tp, fp, fn = IND[col]
    TP, FP, FN = tp @ w, fp @ w, fn @ w
    pr = np.divide(TP, TP + FP, out=np.zeros(6), where=(TP + FP) > 0)
    rc = np.divide(TP, TP + FN, out=np.zeros(6), where=(TP + FN) > 0)
    f1 = np.divide(2 * pr * rc, pr + rc, out=np.zeros(6), where=(pr + rc) > 0)
    return f1.mean()


w1 = np.ones(ncase)
point = {col: macro_f1(col, w1) for col in COLS}

boot = {col: np.empty(B) for col in COLS}
for b in range(B):
    w = np.bincount(rng.integers(0, ncase, ncase), minlength=ncase).astype(float)
    for col in COLS:
        boot[col][b] = macro_f1(col, w)

print(f"=== Per-model macro-F1, 95% case-level bootstrap CI (B={B}, n={ncase} cases) ===")
for col in COLS:
    lo, hi = np.percentile(boot[col], [2.5, 97.5])
    print(f"{NAMES[col]:18} {point[col]:.3f}  [{lo:.3f}, {hi:.3f}]")

print("\n=== Paired differences: Delta macro-F1, 95% CI, P(Delta>0) ===")
pairs = [
    ("microsoft-phi-4", "meta-llama-llama-3.3-70b-instruct", "Phi-4 14B  >  Llama 3.3 70B"),
    ("ensemble", "microsoft-phi-4", "ensemble  >  Phi-4 (best single small)"),
    ("ensemble", "meta-llama-llama-3.3-70b-instruct", "ensemble  >  Llama 3.3 70B"),
    ("microsoft-phi-4", "meta-llama-llama-3.1-8b-instruct", "Phi-4 14B  >  Llama 3.1 8B"),
    ("qwen-qwen-2.5-72b-instruct", "microsoft-phi-4", "Qwen 2.5 72B  >  Phi-4 14B"),
    ("meta-llama-llama-4-maverick", "openai-gpt-oss-120b", "Maverick  vs  gpt-oss-120b"),
    ("openai-gpt-oss-120b", "qwen-qwen-2.5-72b-instruct", "gpt-oss-120b  vs  Qwen 2.5 72B"),
]
for A, Bc, label in pairs:
    d = boot[A] - boot[Bc]
    lo, hi = np.percentile(d, [2.5, 97.5])
    sig = "significant" if (lo > 0 or hi < 0) else "n.s."
    print(f"{label:38} d={point[A]-point[Bc]:+.3f}  [{lo:+.3f}, {hi:+.3f}]  P={ (d>0).mean():.3f}  {sig}")
