"""Run one LLM over the stratified 500-case PMC sample for all phenotypes.

Reads the curated subset with both narrative_full and narrative_redacted columns.
--variant selects which text the LLM sees AND which system prompt is used.

The model's provider (openrouter / featherless) is read from configs/models.yaml
— the runner instantiates the right client per model, not from a CLI arg.

Usage:
  python -m src.run_extraction \
      --model anthropic/claude-opus-4.7 \
      --variant full \
      --out data/results/run_opus-4.7_full.parquet

  python -m src.run_extraction \
      --model medgemma-27b-text-it \
      --variant full \
      --out data/results/run_medgemma_full.parquet   # routed via Featherless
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


def _make_client(provider: str):
    return OpenRouter()  # all hosted panel models route via OpenRouter


def _lookup_provider(model_id: str, models_yaml: Path) -> str:
    """Return the provider string for a given model id, or 'openrouter' default."""
    cfg = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))
    for m in cfg.get("models", []):
        if m.get("id") == model_id:
            return m.get("provider", "openrouter")
    return "openrouter"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=Path("data/cache/cases_curated_500.parquet"),
                    help="Curated stratified 500-case parquet with narrative_full + narrative_redacted")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--variant", choices=["full", "redacted"], default="full",
                    help="Which narrative variant to feed the model")
    ap.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    ap.add_argument("--phenotypes", type=Path, default=Path("configs/phenotypes.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_parquet(args.cases)
    if args.limit:
        df = df.head(args.limit)

    narrative_col = "narrative_full" if args.variant == "full" else "narrative_redacted"
    if narrative_col not in df.columns:
        raise SystemExit(f"Column {narrative_col!r} not found in {args.cases}")

    system_prompt = SYSTEM_PROMPT if args.variant == "full" else SYSTEM_PROMPT_REDACTED

    provider = _lookup_provider(args.model, args.models_config)
    console.print(f"[cyan]Routing {args.model!r} via [bold]{provider}[/bold]")
    client = _make_client(provider)

    pheno = yaml.safe_load(args.phenotypes.read_text(encoding="utf-8"))["phenotypes"]

    rows = []
    for i, row in enumerate(tqdm(df.itertuples(index=False), total=len(df),
                                  desc=f"{args.model} [{args.variant}]")):
        case_text = getattr(row, narrative_col)
        pmid = str(row.PMID)
        try:
            completion = client.complete(
                model=args.model,
                system=system_prompt,
                user=build_user_prompt(case_text, pheno),
                temperature=0.0,
                max_tokens=1024,
            )
            parsed = parse_response(completion.text, pheno)
            for pid, val in parsed.items():
                rows.append({
                    "case_idx": i,
                    "pmid": pmid,
                    "patient_uid": row.patient_uid,
                    "model": args.model,
                    "provider": provider,
                    "variant": args.variant,
                    "phenotype": pid,
                    "present": str(val["present"]),
                    "evidence": val["evidence"],
                    "prompt_tokens": completion.prompt_tokens,
                    "completion_tokens": completion.completion_tokens,
                    "cost_usd": completion.cost_usd,
                    "latency_s": completion.latency_s,
                })
        except Exception as e:
            console.print(f"[red]Error case {i} (pmid {pmid})[/]: {e}")
            for p in pheno:
                rows.append({
                    "case_idx": i,
                    "pmid": pmid,
                    "patient_uid": row.patient_uid,
                    "model": args.model,
                    "provider": provider,
                    "variant": args.variant,
                    "phenotype": p["id"],
                    "present": "error",
                    "evidence": str(e)[:200],
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                    "latency_s": 0.0,
                })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.out)
    client.close()
    console.print(f"[green]Wrote[/] {args.out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
