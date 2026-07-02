"""Strong rule-based phenotype floor: a computable phenotype algorithm.

This is the steelman of the deployed status quo, built to answer the reviewer
objection that the keyword/ConText floor is too weak a baseline. Where the
ConText floor (src/floor_context.py) fires only on an *asserted concept mention*
of the disease, this baseline additionally reads the laboratory and vital-sign
numbers and the disease-specific medications named in Table I, i.e. it is the
maximal rule-based system a hospital could plausibly deploy without an LLM.

Prediction layers (all per case x phenotype):
  pred_keyword  = ConText-asserted concept mention (= floor_context.py `pred`)
  pred_numeric  = a guideline numeric criterion is met from extracted values
  pred_med      = a disease-specific medication/treatment is mentioned (negation-screened)
  pred_strong   = pred_keyword OR pred_numeric OR pred_med   <-- the strong floor
  pred_labmed   = pred_numeric OR pred_med   (labs+meds only, no disease name)

Numeric criteria (Table I; all extracted values are scanned, not just the first):
  t2dm           HbA1c >= 6.5%  OR  fasting glucose >= 126 mg/dL (>=7.0 mmol/L)
  ckd            eGFR < 60 mL/min/1.73m^2  OR  explicit CKD stage 3-5 / G3-G5
  aki            >=2 creatinine values with peak >= 1.5x trough OR a rise >= 0.3 mg/dL
                 (KDIGO delta proxy; creatinine in umol/L auto-converted, value>15 => /88.4)
  heart_failure  LVEF <= 40%  OR  (LVEF >= 50% AND diastolic dysfunction mentioned)
  hypertension   a BP reading >= 130/80 mmHg (systolic>=130 OR diastolic>=80), BP-context-anchored
  obesity        BMI >= 30 kg/m^2

Design choices, documented for the paper:
  - A measured lab/vital value is treated as an asserted fact (not run through
    ConText); a documented number in the narrative is, by construction, present.
  - Medication mentions ARE negation-screened with a short cue window ("no",
    "not on", "denies", "without", "stopped/discontinued") to avoid "not on insulin".
  - The AKI rule is a timestamp-free proxy for the KDIGO delta criterion, since
    case narratives rarely expose the 48h/7d windows in machine-readable form.

Pure python + pandas + pyyaml; runs in the system env (no medspaCy venv needed).
Joins the ConText floor's asserted-keyword column, so run floor_context.py first.

Usage (from repo root):
    python -m src.floor_rulebased
then score with:
    python -m src.score_floor data/results/floor_rulebased_preds.parquet pred_strong
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data" / "cache" / "cases_curated_500.parquet"
FLOOR = ROOT / "data" / "results" / "floor_context_preds.parquet"
OUT = ROOT / "data" / "results" / "floor_rulebased_preds.parquet"

PHENOS = ["t2dm", "ckd", "aki", "heart_failure", "hypertension", "obesity"]

# ---- Negation cues for medication screening (short left-window) -------------
NEG_CUES = [
    "no ", "no history of", "not on", "not taking", "denies", "denied",
    "without", "negative for", "stopped", "discontinued", "ceased",
    "free of", "ruled out", "rule out", "absence of", "never",
]


def _neg_before(text: str, start: int, window: int = 35) -> bool:
    """True if a negation cue appears in the `window` chars before position `start`."""
    left = text[max(0, start - window):start].lower()
    return any(cue in left for cue in NEG_CUES)


# ---- Numeric extractors ------------------------------------------------------
_NUM = r"([0-9]+(?:\.[0-9]+)?)"

RE_HBA1C = re.compile(rf"(?i)\b(?:hba1c|hb\s*a1c|a1c|glycated\s+h[ae]moglobin|glycosylated\s+h[ae]moglobin)\b[^0-9%]{{0,12}}{_NUM}\s*%?")
RE_FGLUC = re.compile(rf"(?i)\bfasting\s+(?:plasma\s+|blood\s+)?glucose\b[^0-9]{{0,12}}{_NUM}\s*(mmol/?l|mg/?dl)?")
RE_EGFR = re.compile(rf"(?i)\b(?:egfr|gfr|estimated\s+gfr)\b[^0-9]{{0,12}}{_NUM}")
RE_CKD_STAGE = re.compile(r"(?i)\b(?:ckd|chronic\s+kidney\s+disease)\s*(?:stage\s*)?(?:g)?\s*([3-5])\b|\bstage\s*(?:g)?\s*([3-5])\s*(?:ckd|chronic\s+kidney)")
RE_CREAT = re.compile(rf"(?i)\b(?:serum\s+)?creatinine\b[^0-9]{{0,14}}{_NUM}\s*(mg/?dl|umol/?l|µmol/?l|mmol/?l)?")
RE_LVEF = re.compile(rf"(?i)\b(?:lvef|ejection\s+fraction|ef)\b[^0-9]{{0,12}}{_NUM}\s*%?")
RE_BMI = re.compile(rf"(?i)\bbmi\b[^0-9]{{0,12}}{_NUM}")
RE_BP = re.compile(r"(?i)([0-9]{2,3})\s*/\s*([0-9]{2,3})\s*(?:mm\s*hg)?")
RE_DIASTOLIC_DYSF = re.compile(r"(?i)diastolic\s+dysfunction|impaired\s+relaxation|hfpef")


def _all_nums(rx: re.Pattern, text: str) -> list[float]:
    out = []
    for m in rx.finditer(text):
        try:
            out.append(float(m.group(1)))
        except (ValueError, IndexError):
            pass
    return out


def num_t2dm(text: str) -> bool:
    for m in RE_HBA1C.finditer(text):
        try:
            if float(m.group(1)) >= 6.5:
                return True
        except ValueError:
            pass
    for m in RE_FGLUC.finditer(text):
        try:
            v = float(m.group(1))
        except ValueError:
            continue
        unit = (m.group(2) or "").lower().replace("/", "")
        if "mmol" in unit:  # convert mmol/L -> mg/dL
            v *= 18.0
        elif v < 30:        # bare number in mmol range -> assume mmol/L
            v *= 18.0
        if v >= 126:
            return True
    return False


def num_ckd(text: str) -> bool:
    for v in _all_nums(RE_EGFR, text):
        if v < 60:
            return True
    for m in RE_CKD_STAGE.finditer(text):
        if m.group(1) or m.group(2):
            return True
    return False


def _creat_values(text: str) -> list[float]:
    vals = []
    for m in RE_CREAT.finditer(text):
        try:
            v = float(m.group(1))
        except ValueError:
            continue
        unit = (m.group(2) or "").lower().replace("/", "").replace("µ", "u")
        if "umol" in unit or "mmol" in unit:
            v /= 88.4          # umol/L -> mg/dL
        elif v > 15:           # bare large number -> assume umol/L
            v /= 88.4
        vals.append(round(v, 3))
    return vals


def num_aki(text: str) -> bool:
    vals = _creat_values(text)
    if len(vals) < 2:
        return False
    lo, hi = min(vals), max(vals)
    return (hi >= 1.5 * lo) or ((hi - lo) >= 0.3)


def num_hf(text: str) -> bool:
    efs = _all_nums(RE_LVEF, text)
    if any(v <= 40 for v in efs):
        return True
    if any(v >= 50 for v in efs) and RE_DIASTOLIC_DYSF.search(text):
        return True
    return False


def num_htn(text: str) -> bool:
    for m in RE_BP.finditer(text):
        # anchor to a BP context: "mmHg" on the match, or BP/pressure within 25 chars left
        tail = text[m.end():m.end() + 6].lower()
        left = text[max(0, m.start() - 25):m.start()].lower()
        anchored = ("mmhg" in tail) or ("mm hg" in tail) or ("bp" in left) or ("pressure" in left) or ("mmhg" in left)
        if not anchored:
            continue
        try:
            sys_, dia_ = int(m.group(1)), int(m.group(2))
        except ValueError:
            continue
        if 70 <= sys_ <= 300 and 30 <= dia_ <= 200 and (sys_ >= 130 or dia_ >= 80):
            return True
    return False


def num_obesity(text: str) -> bool:
    return any(v >= 30 for v in _all_nums(RE_BMI, text))


NUMERIC = {
    "t2dm": num_t2dm, "ckd": num_ckd, "aki": num_aki,
    "heart_failure": num_hf, "hypertension": num_htn, "obesity": num_obesity,
}

# ---- Medication / treatment layer -------------------------------------------
# Disease-specific terms; chosen to minimise cross-condition leakage
# (HF/HTN share many drugs, so HF keeps only HF-specific agents).
MEDS = {
    "t2dm": [
        "metformin", "glipizide", "glimepiride", "gliclazide", "glyburide",
        "sitagliptin", "linagliptin", "saxagliptin", "empagliflozin",
        "dapagliflozin", "canagliflozin", "liraglutide", "dulaglutide",
        "semaglutide", "exenatide", "pioglitazone", "rosiglitazone",
        "sulfonylurea", "sulphonylurea", "oral hypoglycemic", "oral hypoglycaemic",
        "glucose-lowering", "anti-diabetic", "antidiabetic", "insulin glargine",
        "insulin aspart", "insulin lispro", "basal insulin",
    ],
    "ckd": [
        "hemodialysis", "haemodialysis", "peritoneal dialysis", "dialysis",
        "renal replacement therapy", "kidney transplant", "renal transplant",
    ],
    "hypertension": [
        "antihypertensive", "anti-hypertensive", "lisinopril", "enalapril",
        "ramipril", "perindopril", "captopril", "losartan", "valsartan",
        "candesartan", "olmesartan", "telmisartan", "irbesartan", "amlodipine",
        "nifedipine", "felodipine", "hydrochlorothiazide", "chlorthalidone",
        "ace inhibitor", "angiotensin receptor blocker", "calcium channel blocker",
    ],
    "heart_failure": [
        "sacubitril", "entresto", "valsartan-sacubitril", "ivabradine",
        "guideline-directed medical therapy", "gdmt",
    ],
    "obesity": [
        "bariatric surgery", "weight-loss surgery", "gastric bypass",
        "sleeve gastrectomy", "orlistat",
    ],
    "aki": [],  # AKI is not defined by a chronic medication
}
MED_RE = {
    pid: (re.compile("|".join(rf"(?<!\w){re.escape(t)}(?!\w)" for t in terms), re.IGNORECASE)
          if terms else None)
    for pid, terms in MEDS.items()
}


def med_hit(pid: str, text: str) -> bool:
    rx = MED_RE.get(pid)
    if rx is None:
        return False
    for m in rx.finditer(text):
        if not _neg_before(text, m.start()):
            return True
    return False


def main():
    cases = pd.read_parquet(CASES)[["patient_uid", "PMID", "narrative_full"]]
    floor = pd.read_parquet(FLOOR)[["patient_uid", "phenotype", "pred"]].rename(
        columns={"pred": "pred_keyword"})
    print(f"{len(cases)} cases")

    rows = []
    for c in cases.itertuples(index=False):
        text = getattr(c, "narrative_full") or ""
        for pid in PHENOS:
            num = bool(NUMERIC[pid](text))
            med = bool(med_hit(pid, text))
            rows.append({
                "patient_uid": getattr(c, "patient_uid"),
                "pmid": getattr(c, "PMID"),
                "phenotype": pid,
                "pred_numeric": int(num),
                "pred_med": int(med),
            })
    rb = pd.DataFrame(rows)
    df = rb.merge(floor, on=["patient_uid", "phenotype"], how="left")
    df["pred_keyword"] = df["pred_keyword"].fillna(0).astype(int)
    df["pred_labmed"] = ((df.pred_numeric == 1) | (df.pred_med == 1)).astype(int)
    df["pred_strong"] = ((df.pred_keyword == 1) | (df.pred_numeric == 1) | (df.pred_med == 1)).astype(int)

    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}  ({len(df)} rows)")
    print("layer positives:",
          df[["pred_keyword", "pred_numeric", "pred_med", "pred_labmed", "pred_strong"]].sum().to_dict())


if __name__ == "__main__":
    main()
