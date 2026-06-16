"""Re-run the OpenRouter panel models at a PINNED quantization, recording the
served provider per call.

This closes the precision-provenance gap in the original runs: OpenRouter's
default routing is price-first, so it silently served a mix of fp8/fp4/int4/bf16
across providers, and we only logged ``provider = openrouter``. Here we pin the
quantization (``provider.quantizations``) with ``allow_fallbacks=False`` so a
request can never drift to a different-precision provider, and we write both the
pinned precision and the provider OpenRouter actually used into the parquet.

Pins (chosen as the lowest near-lossless precision each model is actually
offered at on OpenRouter; see the hardware table in the paper):

  meta-llama/llama-4-maverick        -> fp8    (no bf16/fp4 endpoint exists)
  openai/gpt-oss-120b                -> fp4    (its native MXFP4 form)
  qwen/qwen-2.5-72b-instruct         -> fp8
  meta-llama/llama-3.3-70b-instruct  -> fp8
  microsoft/phi-4                    -> bf16   (no fp8 endpoint; bf16 is the clean option)
  meta-llama/llama-3.1-8b-instruct   -> fp8

MedGemma is self-hosted at bf16 and is NOT re-run here (its tier is the same at
bf16 or 4-bit, so the existing run stands).

Usage:
  python -m src.run_extraction_pinned --model microsoft/phi-4 --variant full \
      --out data/results/run_microsoft-phi-4_full_pinned.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml
from rich.console import Console
from tqdm import tqdm

from src.openrouter_client import OpenRouter
from src.prompts import SYSTEM_PROMPT, SYSTEM_PROMPT_REDACTED, build_user_prompt, parse_response

console = Console()

# Pinned quantization per model (OpenRouter `provider.quantizations` value).
PINS: dict[str, str] = {
    "meta-llama/llama-4-maverick": "fp8",
    "openai/gpt-oss-120b": "fp4",
    "qwen/qwen-2.5-72b-instruct": "fp8",
    "meta-llama/llama-3.3-70b-instruct": "fp8",
    "microsoft/phi-4": "bf16",
    "meta-llama/llama-3.1-8b-instruct": "fp8",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=Path("data/cache/cases_curated_500.parquet"),
                    help="Curated 500-case parquet with narrative_full + narrative_redacted")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--variant", choices=["full", "redacted"], default="full")
    ap.add_argument("--phenotypes", type=Path, default=Path("configs/phenotypes.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.model not in PINS:
        raise SystemExit(f"No pinned precision for {args.model!r}. Known: {list(PINS)}")
    quant = PINS[args.model]

    df = pd.read_parquet(args.cases)
    if args.limit:
        df = df.head(args.limit)

    narrative_col = "narrative_full" if args.variant == "full" else "narrative_redacted"
    if narrative_col not in df.columns:
        raise SystemExit(f"Column {narrative_col!r} not found in {args.cases}")
    system_prompt = SYSTEM_PROMPT if args.variant == "full" else SYSTEM_PROMPT_REDACTED

    pheno = yaml.safe_load(args.phenotypes.read_text(encoding="utf-8"))["phenotypes"]

    # Pin precision; allow_fallbacks=False means a call FAILS rather than silently
    # switching to a provider at another precision. require_parameters keeps temp=0
    # honored (drops providers that would ignore it).
    provider_cfg = {
        "provider": {
            "quantizations": [quant],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
    }

    client = OpenRouter()
    console.print(f"[cyan]{args.model!r} pinned to [bold]{quant}[/bold] ({args.variant})")

    rows = []
    for i, row in enumerate(tqdm(df.itertuples(index=False), total=len(df),
                                  desc=f"{args.model} [{args.variant}/{quant}]")):
        case_text = getattr(row, narrative_col)
        pmid = str(row.PMID)
        try:
            completion = client.complete(
                model=args.model,
                system=system_prompt,
                user=build_user_prompt(case_text, pheno),
                temperature=0.0,
                max_tokens=1024,
                extra=provider_cfg,
            )
            # OpenRouter returns the upstream provider name in the response body.
            served_provider = str(completion.raw.get("provider", ""))
            parsed = parse_response(completion.text, pheno)
            for pid, val in parsed.items():
                rows.append({
                    "case_idx": i, "pmid": pmid, "patient_uid": row.patient_uid,
                    "model": args.model, "provider": "openrouter",
                    "served_provider": served_provider, "pinned_quant": quant,
                    "variant": args.variant, "phenotype": pid,
                    "present": str(val["present"]), "evidence": val["evidence"],
                    "prompt_tokens": completion.prompt_tokens,
                    "completion_tokens": completion.completion_tokens,
                    "cost_usd": completion.cost_usd, "latency_s": completion.latency_s,
                })
        except Exception as e:  # noqa: BLE001 — record the failure as a cell, keep going
            console.print(f"[red]Error case {i} (pmid {pmid})[/]: {e}")
            for p in pheno:
                rows.append({
                    "case_idx": i, "pmid": pmid, "patient_uid": row.patient_uid,
                    "model": args.model, "provider": "openrouter",
                    "served_provider": "", "pinned_quant": quant,
                    "variant": args.variant, "phenotype": p["id"],
                    "present": "error", "evidence": str(e)[:200],
                    "prompt_tokens": 0, "completion_tokens": 0,
                    "cost_usd": 0.0, "latency_s": 0.0,
                })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(args.out)
    client.close()
    served = sorted(p for p in out_df["served_provider"].unique().tolist() if p)
    console.print(f"[green]Wrote[/] {args.out}  ({len(out_df)} rows)  served by: {served}")


if __name__ == "__main__":
    main()
