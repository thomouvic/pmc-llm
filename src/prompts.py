"""Extraction prompts for the PMC-Patients benchmark.

Prompts produce structured JSON the verifier can parse: per phenotype, {present, evidence}.
"""
from __future__ import annotations

import json
from typing import Any


SYSTEM_PROMPT = """You are a clinical information extraction assistant. \
You read a single patient case narrative and decide, for each listed condition, whether the \
patient HAS that condition based on the narrative.

Rules:
1. Respond ONLY with valid JSON matching the requested schema. No prose outside the JSON.
2. For each condition, return: {"present": true|false|"uncertain", "evidence": "<verbatim quote from the case, max 200 chars>"}.
3. "present": true means there is clear evidence in the narrative that the patient has the condition.
4. "present": false means there is clear evidence that the patient does NOT have it.
5. "present": "uncertain" means the narrative is silent or ambiguous about it.
6. The "evidence" quote must be copied verbatim from the case text. If "present" is "uncertain", use "".
7. Do not infer beyond what the text says.
"""


SYSTEM_PROMPT_REDACTED = """You are a clinical information extraction assistant. \
You read a single patient case narrative and decide, for each listed condition, whether the \
patient HAS that condition based on the clinical evidence (symptoms, lab values, treatments, history).

Some explicit phenotype mentions in the case below may have been replaced with the token \
[PHENOTYPE_MASKED]. The masked token may stand for any of the listed conditions or for an \
unrelated medical term — infer from context, not from the presence of the mask.

Rules:
1. Respond ONLY with valid JSON matching the requested schema. No prose outside the JSON.
2. For each condition, return: {"present": true|false|"uncertain", "evidence": "<verbatim quote from the case, max 200 chars>"}.
3. "present": true means there is clear clinical evidence (e.g. labs, imaging, treatment, history) that the patient has the condition.
4. "present": false means there is clear evidence that the patient does NOT have it.
5. "present": "uncertain" means the narrative is silent or ambiguous about it.
6. The "evidence" quote must be copied verbatim from the case text. If "present" is "uncertain", use "".
7. Do NOT base your decision on whether the token [PHENOTYPE_MASKED] appears — reason from the clinical evidence only.
"""


def build_user_prompt(case_text: str, phenotypes: list[dict[str, Any]]) -> str:
    """Construct the user-side prompt with the case + the phenotype list."""
    lines = [
        "PATIENT CASE NARRATIVE:",
        "---",
        case_text.strip(),
        "---",
        "",
        "EVALUATE EACH OF THE FOLLOWING CONDITIONS:",
    ]
    schema_keys = []
    for p in phenotypes:
        lines.append(f"- {p['id']}: {p['name']} (criterion: {p['operational_criterion']})")
        schema_keys.append(p["id"])

    schema_example = {k: {"present": "true|false|uncertain", "evidence": "..."} for k in schema_keys}
    lines.extend([
        "",
        "Respond with a single JSON object matching this exact shape:",
        json.dumps(schema_example, indent=2),
    ])
    return "\n".join(lines)


def parse_response(raw: str, phenotypes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Best-effort JSON parse with fallbacks. Returns dict keyed by phenotype id."""
    out: dict[str, dict[str, Any]] = {}
    # Strip code fences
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
                    out[pid] = {
                        "present": entry.get("present", "uncertain"),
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
