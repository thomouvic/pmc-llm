"""Fetch MeSH Entry Terms for each phenotype's anchor descriptor.

Output: configs/phenotype_synonyms.yaml — authoritative synonym lists sourced
from NCBI MeSH rather than Claude-drafted lists. Used by verifier.py as the
concept-layer mention lexicon.

The NCBI E-utilities efetch endpoint for db=mesh returns a plaintext descriptor
record, NOT XML. It also requires the numeric UID form (D003924 -> 68003924,
replace the leading "D" with "68"). We parse the "Entry Terms:" indented block
that appears between the descriptor's tree numbers and the next section
("Previous Indexing", "See Also", "All MeSH Categories").

Run from repo root:
    python -m src.fetch_mesh_synonyms
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def _descriptor_ui_to_efetch_id(mesh_ui: str) -> str:
    """D003924 -> 68003924. Other prefixes (C, Q, ...) left alone."""
    if mesh_ui.startswith("D") and mesh_ui[1:].isdigit():
        return "68" + mesh_ui[1:]
    return mesh_ui


def fetch_descriptor_text(mesh_ui: str, api_key: str | None, email: str | None) -> str:
    params = {"db": "mesh", "id": _descriptor_ui_to_efetch_id(mesh_ui), "retmode": "xml"}
    if api_key:
        params["api_key"] = api_key
    if email:
        params["email"] = email
    with httpx.Client(timeout=30.0) as client:
        r = client.get(EFETCH_URL, params=params)
        r.raise_for_status()
        return r.text


def parse_descriptor(text: str) -> tuple[str, list[str]]:
    """Return (descriptor_name, ordered unique Entry Term list).

    The response shape:
        1: Diabetes Mellitus, Type 2
        <scope note paragraph>
        ...
        Entry Terms:
            term 1
            term 2
            ...
                                       <- blank line ends block
        Previous Indexing:
            ...
    """
    lines = text.splitlines()

    name = ""
    for line in lines:
        s = line.strip()
        if not s:
            continue
        # The first non-empty line is "1: <descriptor name>".
        if s.startswith("1:"):
            name = s[2:].strip()
        else:
            name = s
        break

    entry_terms: list[str] = []
    in_block = False
    for line in lines:
        stripped = line.strip()
        if not in_block:
            if stripped.lower().startswith("entry terms"):
                in_block = True
                # Same-line value after the colon, if any
                if ":" in stripped:
                    tail = stripped.split(":", 1)[1].strip()
                    if tail:
                        entry_terms.append(tail)
            continue
        # In-block: blank line OR a new top-level section heading ends the block.
        if not stripped:
            break
        # New section heading: appears at zero indentation and ends with ':'.
        if not line.startswith(" ") and stripped.endswith(":"):
            break
        # Skip the "All MeSH Categories" tree dump (would only fire if no blank
        # separator preceded it; defensive).
        if "All MeSH Categories" in stripped:
            break
        entry_terms.append(stripped)

    # Dedupe case-insensitively, preserve first-seen ordering
    seen: set[str] = set()
    uniq: list[str] = []
    for t in entry_terms:
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(t)
    return name, uniq


def main() -> None:
    phen_yaml = yaml.safe_load((ROOT / "configs" / "phenotypes.yaml").read_text(encoding="utf-8"))
    api_key = os.environ.get("NCBI_API_KEY") or None
    email = os.environ.get("NCBI_EMAIL") or None

    out: dict = {"phenotypes": {}}
    for p in phen_yaml["phenotypes"]:
        pid = p["id"]
        ui_list = p.get("mesh_ids") or []
        if not ui_list:
            print(f"SKIP {pid}: no mesh_ids in config", file=sys.stderr)
            continue
        ui = ui_list[0]
        print(f"Fetching {pid} <- {ui} ...", flush=True)
        text = fetch_descriptor_text(ui, api_key, email)
        name, terms = parse_descriptor(text)
        # Prepend descriptor's own preferred name if absent
        if name and name.lower() not in {t.lower() for t in terms}:
            terms = [name] + terms
        out["phenotypes"][pid] = {
            "mesh_ui": ui,
            "name": name,
            "entry_terms": terms,
        }
        print(f"  -> {len(terms)} entry terms (name={name!r})", flush=True)
        time.sleep(0.12 if api_key else 0.34)

    out_path = ROOT / "configs" / "phenotype_synonyms.yaml"
    out_path.write_text(
        yaml.safe_dump(out, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"\nWrote {out_path}")
    for pid, payload in out["phenotypes"].items():
        print(f"  {pid:<16s} name={payload['name']!r}  n_terms={len(payload['entry_terms'])}")


if __name__ == "__main__":
    main()
