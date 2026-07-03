"""Self-hosted MedGemma 4B for the R2.3 harmonized-prompt ablation (Fir H100 MIG).

Reuses the model loading / chat-template / generation machinery from
src.run_medgemma_local unchanged, and only swaps the light prompt for the judges'
harmonized rubric (src.prompts_harmonized), exactly as src.run_harmonized does for
the OpenRouter panel. FULL (non-redacted) narratives, greedy decoding (do_sample=False,
temperature 0 equivalent), max_new_tokens 1024 -- same settings as the main MedGemma run.

Writes data/results/run_google-medgemma-4b-it_harmonized.parquet in the same schema as
the light run (provider="fir_self_hosted"). Parse/error handling matches the pipeline:
uncertain/unparseable -> negative call; empty/exception -> "error" (dropped by the scorer).

Usage (inside the Fir job, from the paper-pmc repo root):
  python -m src.run_medgemma_harmonized \
      --out data/results/run_google-medgemma-4b-it_harmonized.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml
from tqdm import tqdm

from src.run_medgemma_local import (
    MODEL_ID,
    DEFAULT_MODEL_DIR,
    _load_model,
    _build_inputs,
    _generate,
)
from src.prompts_harmonized import (
    HARMONIZED_SYSTEM_PROMPT,
    build_user_prompt_harmonized,
    parse_response_harmonized,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=Path("data/cache/cases_curated_500.parquet"))
    ap.add_argument("--phenotypes", type=Path, default=Path("configs/phenotypes.yaml"))
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    df = pd.read_parquet(args.cases)
    if args.limit:
        df = df.head(args.limit)
    if "narrative_full" not in df.columns:
        raise SystemExit(f"Column 'narrative_full' not found in {args.cases}")

    pheno = yaml.safe_load(args.phenotypes.read_text(encoding="utf-8"))["phenotypes"]

    print(f"[medgemma-harmonized] loading model from {args.model_dir} ...", flush=True)
    tok_or_proc, model, mode = _load_model(args.model_dir)
    device = next(model.parameters()).device
    print(f"[medgemma-harmonized] loaded ({mode}). CUDA={torch.cuda.is_available()} device={device}",
          flush=True)
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        props = torch.cuda.get_device_properties(0)
        print(f"[medgemma-harmonized] CUDA-visible: {total_b/1e9:.1f} GB total, {free_b/1e9:.1f} GB free; "
              f"device='{props.name}'", flush=True)

    rows = []
    total = len(df)
    for i, row in enumerate(tqdm(df.itertuples(index=False), total=total,
                                 desc="medgemma-4b [harmonized]")):
        case_text = row.narrative_full
        pmid = str(row.PMID)
        try:
            inputs = _build_inputs(tok_or_proc, mode, HARMONIZED_SYSTEM_PROMPT,
                                   build_user_prompt_harmonized(case_text), device)
            text, ptoks, ctoks, lat = _generate(tok_or_proc, model, inputs,
                                                 max_new_tokens=args.max_new_tokens)
            parsed = parse_response_harmonized(text, pheno)
            for pid, val in parsed.items():
                rows.append({
                    "case_idx": i, "pmid": pmid, "patient_uid": row.patient_uid,
                    "model": MODEL_ID, "provider": "fir_self_hosted", "variant": "harmonized",
                    "phenotype": pid, "present": str(val["present"]), "evidence": val["evidence"],
                    "prompt_tokens": ptoks, "completion_tokens": ctoks,
                    "cost_usd": 0.0, "latency_s": lat,
                })
        except Exception as e:  # noqa: BLE001
            print(f"[medgemma-harmonized] error case {i} pmid {pmid}: {e!r}", flush=True)
            for p in pheno:
                rows.append({
                    "case_idx": i, "pmid": pmid, "patient_uid": row.patient_uid,
                    "model": MODEL_ID, "provider": "fir_self_hosted", "variant": "harmonized",
                    "phenotype": p["id"], "present": "error", "evidence": str(e)[:200],
                    "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "latency_s": 0.0,
                })

        if (i + 1) % 50 == 0:
            print(f"[medgemma-harmonized] done {i+1}/{total} cases", flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(args.out.with_suffix(args.out.suffix + ".partial"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.out)
    partial = args.out.with_suffix(args.out.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    print(f"[medgemma-harmonized] wrote {args.out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
