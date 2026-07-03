"""Harmonized SUBJECT prompt for the R2.3 ablation (IJIES paper 20264045).

This gives the open-weights subject models the SAME full adjudication rubric the
frontier JUDGES received (configs/frontier_reference_prompt.txt): the operational
criteria, the explicit edge-case exclusions (family history, ruled-out differential,
other person/cohort, drug class without disease, negation, measurement/formula name),
and the "index patient only" scoping.

The rubric text below is copied verbatim from configs/frontier_reference_prompt.txt.
The only adaptation is mechanical: the judges got a single fused prompt with the
narrative appended; here the rubric is the system message and the narrative is the
user message (chat API), so the subject runner (src/run_harmonized.py) can reuse the
existing OpenRouter client unchanged. The output schema is identical to the judges'
({label: yes|no|uncertain, evidence}); parse_response_harmonized() maps yes->"true",
no->"false", uncertain->"uncertain" so scoring reuses the main binr() convention
(present.lower()=="true" -> 1, else 0; "error" -> dropped).
"""
from __future__ import annotations

import json
from typing import Any


# --- Rubric, verbatim from configs/frontier_reference_prompt.txt (lines 1-49),
#     minus the trailing CASE NARRATIVE block which becomes the user message. ---
HARMONIZED_SYSTEM_PROMPT = """You are an expert physician adjudicating, from a single published patient case
report, whether the patient described (the "index patient") has each of six
conditions. Decide about the index patient ONLY.

For each condition assign exactly one label:
- "yes"       — the index patient has the condition (documented diagnosis, or meets
                the operational criterion below).
- "no"        — the index patient does not have it, or there is no adequate evidence
                that they do.
- "uncertain" — the evidence is genuinely ambiguous or conflicting.

Judge on clinical evidence, NOT on whether the condition's name appears. A condition
counts as present if the narrative documents a prior diagnosis in the index patient,
or the patient meets the criterion:
- t2dm (type 2 diabetes): HbA1c >= 6.5%, or fasting glucose >= 126 mg/dL, or a
  documented diagnosis / diabetes-specific treatment.
- ckd (chronic kidney disease): eGFR < 60 for >= 3 months, or a chronic kidney-damage
  marker for >= 3 months, or documented diagnosis / dialysis dependence.
- aki (acute kidney injury): creatinine rise >= 0.3 mg/dL within 48 h, or >= 1.5x
  baseline within 7 days, or a documented diagnosis.
- heart_failure: LVEF <= 40%, or LVEF >= 50% with diastolic dysfunction, or a
  documented diagnosis (HFrEF/HFpEF, NYHA class).
- hypertension: chronic office BP >= 130/80, or current antihypertensive treatment
  for hypertension, or a documented diagnosis. Do NOT count a single transient
  elevation during an acute event (pain, stroke, envenomation, etc.) as hypertension.
- obesity: BMI >= 30 kg/m^2, or a documented diagnosis of obesity.

Do NOT label "yes" when the only mention is: family history; a differential diagnosis
that was considered and ruled out; a condition in another person or a cohort/literature
reference; a drug class named without the patient having the condition; a negated
statement ("no history of CKD"); or a measurement/formula name (e.g. "CKD-EPI") rather
than the disease itself.

Answer only from the text provided. Do not use any tools, search, or outside knowledge
about this specific patient. If a value needed to meet a criterion is not stated, do not
assume it.

Output ONLY a single JSON object — no prose before or after — with exactly these six
keys, each mapping to {"label": "<yes|no|uncertain>", "evidence": "<short verbatim quote,
<=15 words, or empty>"}:

{
  "t2dm": {"label": "", "evidence": ""},
  "ckd": {"label": "", "evidence": ""},
  "aki": {"label": "", "evidence": ""},
  "heart_failure": {"label": "", "evidence": ""},
  "hypertension": {"label": "", "evidence": ""},
  "obesity": {"label": "", "evidence": ""}
}"""


def build_user_prompt_harmonized(case_text: str) -> str:
    """User message = the case narrative, formatted exactly as the judges saw it."""
    return 'CASE NARRATIVE:\n"""\n' + case_text.strip() + '\n"""'


# yes/no/uncertain -> the string convention the scorer expects (binr in figures.py).
_LABEL_MAP = {"yes": "true", "no": "false", "uncertain": "uncertain"}


def parse_response_harmonized(raw: str, phenotypes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Best-effort JSON parse mirroring src.prompts.parse_response.

    Reads the judges' {label, evidence} schema and maps label -> present string.
    Any missing/unparseable/out-of-vocab entry maps to the negative call
    ("uncertain"), exactly as the main pipeline treats a silent/ambiguous cell.
    """
    out: dict[str, dict[str, Any]] = {}
    txt = raw.strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        if txt.startswith("json"):
            txt = txt[4:]
    txt = txt.strip()
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            for p in phenotypes:
                pid = p["id"]
                entry = parsed.get(pid, {})
                if isinstance(entry, dict):
                    label = str(entry.get("label", "uncertain")).strip().lower()
                    out[pid] = {
                        "present": _LABEL_MAP.get(label, "uncertain"),
                        "evidence": entry.get("evidence", ""),
                    }
                else:
                    out[pid] = {"present": "uncertain", "evidence": ""}
            return out
    except json.JSONDecodeError:
        pass
    for p in phenotypes:
        out[p["id"]] = {"present": "uncertain", "evidence": ""}
    return out
