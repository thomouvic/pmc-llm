"""Generate the four figures for the deployability paper.

Reads the frozen results in data/results/ and writes PDFs to
paper/figures/. All quality numbers are recomputed from the
parquets here (not transcribed), so the figures regenerate if the data changes.

Run (from repo root):  python src/figures.py
"""
from __future__ import annotations
from pathlib import Path
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
# Vector PDF output with TrueType fonts (fonttype 42), NOT Type 3 (IEEE PDF-check rejects Type 3).
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.size"] = 8  # keep figure text at or below body-text size
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RESULTS = (HERE / ".." / "data" / "results").resolve()
OUT = (HERE / ".." / "figures").resolve()
OUT.mkdir(parents=True, exist_ok=True)

PHENOS = ["t2dm", "ckd", "aki", "heart_failure", "hypertension", "obesity"]
PHENO_SHORT = {"t2dm": "T2DM", "ckd": "CKD", "aki": "AKI",
               "heart_failure": "HF", "hypertension": "HTN", "obesity": "Obesity"}

# slug -> (display, VRAM GB at the precision the model was evaluated at)
MODELS = {
    "meta-llama-llama-4-maverick":       ("Llama 4 Maverick", 400),
    "openai-gpt-oss-120b":               ("gpt-oss-120b",      64),
    "qwen-qwen-2.5-72b-instruct":        ("Qwen 2.5 72B",      73),
    "meta-llama-llama-3.3-70b-instruct": ("Llama 3.3 70B",     70),
    "microsoft-phi-4":                   ("Phi-4 14B",         28),
    "meta-llama-llama-3.1-8b-instruct":  ("Llama 3.1 8B",       8),
    "google-medgemma-4b-it":             ("MedGemma 4B",        8),
}
SMALL_ENSEMBLE = ["google-medgemma-4b-it", "meta-llama-llama-3.1-8b-instruct", "microsoft-phi-4"]

# total parameters (B) -- used to order the per-condition views by model size
# (capability), distinct from the deployment VRAM used by the frontier figure.
PARAMS = {
    "meta-llama-llama-4-maverick":       400,
    "openai-gpt-oss-120b":               117,
    "qwen-qwen-2.5-72b-instruct":        73,
    "meta-llama-llama-3.3-70b-instruct": 70,
    "microsoft-phi-4":                   14,
    "meta-llama-llama-3.1-8b-instruct":  8,
    "google-medgemma-4b-it":             4,
}

# ---------- load + scoring ----------
ref = pd.read_parquet(RESULTS / "frontier_reference_consensus.parquet")
agreed = ref[ref.reference_label.isin(["yes", "no"])].copy()
agreed["ref"] = (agreed.reference_label == "yes").astype(int)
hard = ref[ref.hard_case == True].copy()  # noqa: E712


def binr(slug, variant="full"):
    p = pd.read_parquet(RESULTS / f"run_{slug}_{variant}.parquet")[["patient_uid", "phenotype", "present"]].copy()
    p["pred"] = np.where(p.present.str.lower() == "true", 1.0,
                         np.where(p.present.str.lower() == "error", np.nan, 0.0))
    return p[["patient_uid", "phenotype", "pred"]]


def f1(tp, fp, fn):
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def per_pheno_f1(preds):
    m = preds.merge(agreed, on=["patient_uid", "phenotype"])
    out = {}
    for ph in PHENOS:
        g = m[m.phenotype == ph]
        tp = int(((g.pred == 1) & (g.ref == 1)).sum())
        fp = int(((g.pred == 1) & (g.ref == 0)).sum())
        fn = int(((g.pred == 0) & (g.ref == 1)).sum())
        out[ph] = f1(tp, fp, fn)
    return out


def macro(preds):
    d = per_pheno_f1(preds)
    return float(np.mean([d[p] for p in PHENOS]))


# per-model
model_macro, model_pheno = {}, {}
for slug in MODELS:
    pr = binr(slug)
    model_macro[slug] = macro(pr)
    model_pheno[slug] = per_pheno_f1(pr)

# ensemble (majority of 3 small)
ens = None
for slug in SMALL_ENSEMBLE:
    pp = binr(slug).rename(columns={"pred": slug})
    ens = pp if ens is None else ens.merge(pp, on=["patient_uid", "phenotype"])
ens["pred"] = (ens[SMALL_ENSEMBLE].sum(axis=1) >= 2).astype(int)
ens_macro = macro(ens[["patient_uid", "phenotype", "pred"]])

# ConText floor (reported baseline) = floor_context_preds.pred
floor = pd.read_parquet(RESULTS / "floor_context_preds.parquet")[["patient_uid", "phenotype", "pred"]]
floor_macro = macro(floor)

# panel positive-fraction per cell (for the risk map)
panel = None
for slug in MODELS:
    pp = binr(slug).rename(columns={"pred": slug})
    panel = pp if panel is None else panel.merge(pp, on=["patient_uid", "phenotype"], how="outer")
panel["posfrac"] = panel[list(MODELS)].mean(axis=1, skipna=True)

print("floor macroF1 =", round(floor_macro, 3),
      "| ensemble =", round(ens_macro, 3),
      "| models:", {MODELS[s][0]: round(model_macro[s], 3) for s in MODELS})

# =====================================================================
# FIG 1 -- deployment frontier: macro-F1 vs hardware (int4 VRAM, log x)
# =====================================================================
fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.axhspan(0, 2, alpha=0)  # noop to keep limits sane
ax.axhline(floor_macro, ls="--", color="#b00", lw=1.2)
ax.axhline(1.0, ls="--", color="#080", lw=1.2)
ax.text(120, floor_macro + 0.004, f"keyword floor ({floor_macro:.3f})", color="#b00", fontsize=8, ha="center", va="bottom")
ax.text(120, 0.999, "frontier ceiling (1.00)", color="#080", fontsize=8, ha="center", va="top")
# hardware regions
ax.axvspan(5, 32, color="#2ca02c", alpha=0.06)
ax.axvspan(32, 80, color="#1f77b4", alpha=0.06)
ax.axvspan(80, 520, color="#d62728", alpha=0.06)
ax.text(13, 0.815, "consumer GPU", fontsize=7.5, color="#2ca02c", ha="center")
ax.text(50, 0.815, "single 80GB GPU", fontsize=7.5, color="#1f77b4", ha="center")
ax.text(200, 0.815, "multi-GPU\nnode", fontsize=7.5, color="#d62728", ha="center")
# per-model label placement (x-multiplier, y-offset, va, ha) to avoid collisions
LBL = {
    "Llama 4 Maverick": (0.95, 0.006, "bottom", "right"),
    "gpt-oss-120b":     (1.05, 0.006, "bottom", "left"),
    "Qwen 2.5 72B":     (1.05, -0.010, "top", "left"),
    "Llama 3.3 70B":    (1.08, -0.013, "top", "left"),
    "Phi-4 14B":        (1.10, -0.012, "top", "left"),
    "Llama 3.1 8B":     (1.06, -0.012, "top", "left"),
    "MedGemma 4B":      (1.06, 0.011, "bottom", "left"),
}
for slug, (name, vram) in MODELS.items():
    y = model_macro[slug]
    ax.scatter(vram, y, s=55, color="#333", zorder=5)
    mx, dy, va, ha = LBL[name]
    ax.annotate(name, (vram, y), xytext=(vram * mx, y + dy), fontsize=7.5, va=va, ha=ha)
# ensemble
ax.scatter(28, ens_macro, s=80, marker="*", color="#ff7f0e", zorder=6, edgecolor="k", linewidth=0.4)
ax.annotate("3-small ensemble", (28, ens_macro), xytext=(30, ens_macro + 0.008), fontsize=7.5, color="#cc6600")
ax.set_xscale("log")
ax.set_xticks([8, 32, 80, 400])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("Required GPU memory at evaluated precision (GB, log scale)")
ax.set_ylabel("macro-F1 vs frontier ceiling")
ax.set_ylim(0.785, 1.01)
ax.set_xlim(5, 520)
fig.tight_layout()
fig.savefig(OUT / "F1_deployment_frontier.pdf", dpi=200)
plt.close(fig)

# =====================================================================
# FIG 2 -- per-condition F1 heatmap (models x conditions)
# =====================================================================
order = sorted(MODELS, key=lambda s: PARAMS[s])  # small -> large by parameters
mat = np.array([[model_pheno[s][ph] for ph in PHENOS] for s in order])
fig, ax = plt.subplots(figsize=(6.2, 3.8))
im = ax.imshow(mat, cmap="RdYlGn", vmin=0.60, vmax=1.0, aspect="auto")
ax.set_xticks(range(len(PHENOS)))
ax.set_xticklabels([PHENO_SHORT[p] for p in PHENOS])
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{MODELS[s][0]}" for s in order])
for i in range(len(order)):
    for j in range(len(PHENOS)):
        v = mat[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                color="white" if v >= 0.93 else "black", fontsize=8)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("F1")
fig.tight_layout()
fig.savefig(OUT / "F2_per_condition_heatmap.pdf", dpi=200)
plt.close(fig)

# =====================================================================
# FIG 3 -- keyword floor error decomposition (FP vs FN per condition)
# =====================================================================
mfl = floor.merge(agreed, on=["patient_uid", "phenotype"])
fps, fns = [], []
for ph in PHENOS:
    g = mfl[mfl.phenotype == ph]
    fps.append(int(((g.pred == 1) & (g.ref == 0)).sum()))
    fns.append(int(((g.pred == 0) & (g.ref == 1)).sum()))
x = np.arange(len(PHENOS))
w = 0.38
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.bar(x - w / 2, fps, w, label="false positives (over-call)", color="#1f77b4")
ax.bar(x + w / 2, fns, w, label="false negatives (missed)", color="#d62728")
ax.set_xticks(x)
ax.set_xticklabels([PHENO_SHORT[p] for p in PHENOS])
ax.set_ylabel("count (vs frontier reference)")
ax.legend(fontsize=8)
for xi, (a, b) in enumerate(zip(fps, fns)):
    ax.text(xi - w / 2, a + 0.8, str(a), ha="center", fontsize=7.5)
    ax.text(xi + w / 2, b + 0.8, str(b), ha="center", fontsize=7.5)
fig.tight_layout()
fig.savefig(OUT / "F3_floor_errors.pdf", dpi=200)
plt.close(fig)

# =====================================================================
# FIG 4 -- hard-case risk map (distribution + panel division)
# =====================================================================
hc = hard.phenotype.value_counts().reindex(PHENOS).fillna(0).astype(int)
# panel division: fraction of cells with 0.2 < posfrac < 0.8
hv = panel.merge(hard[["patient_uid", "phenotype"]], on=["patient_uid", "phenotype"]).posfrac
av = panel.merge(agreed[["patient_uid", "phenotype"]], on=["patient_uid", "phenotype"]).posfrac
div = lambda v: float(((v > 0.2) & (v < 0.8)).mean()) * 100
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
axes[0].bar([PHENO_SHORT[p] for p in PHENOS], [hc[p] for p in PHENOS], color="#6a3d9a")
axes[0].set_ylabel("frontier-disagreement (hard) cases")
axes[0].set_ylim(0, 26)
axes[1].bar(["agreed\ncells", "hard\ncells"], [div(av), div(hv)], color=["#999", "#d62728"], width=0.6)
axes[1].set_ylabel("% of cells where the open panel is divided")
axes[1].set_ylim(0, 62)
for i, val in enumerate([div(av), div(hv)]):
    axes[1].text(i, val + 1, f"{val:.0f}%", ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "F4_hard_cases.pdf", dpi=200)
plt.close(fig)

print("wrote:", *[p.name for p in sorted(OUT.glob('F*.pdf'))])
