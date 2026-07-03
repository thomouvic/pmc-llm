"""Run the R2.3 harmonized-prompt ablation: subject models with the JUDGES' rubric.

Mirrors src/run_extraction.py (same OpenRouter client, temp 0, max_tokens 1024,
retries, FULL narratives, same parse->present->parquet convention) but swaps the
light SYSTEM_PROMPT/build_user_prompt/parse_response for the harmonized rubric in
src/prompts_harmonized.py. Writes to data/results/run_<slug>_harmonized.parquet.
Does NOT touch the existing _full.parquet outputs.

Usage (from repo root):
  python -m src.run_harmonized --model microsoft/phi-4                 # -> run_microsoft-phi-4_harmonized.parquet
  python -m src.run_harmonized --model microsoft/phi-4 --limit 1       # 1-case smoke test
  python -m src.run_harmonized --all                                   # all 6 OpenRouter panel models

Emits explicit SUCCESS:/FAILURE: markers per model so a background watcher can
distinguish completion from a silent crash.
"""
from __future__ import annotations

import argparse
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml
from rich.console import Console
from tqdm import tqdm

from src.openrouter_client import OpenRouter
from src.prompts_harmonized import (
    HARMONIZED_SYSTEM_PROMPT,
    build_user_prompt_harmonized,
    parse_response_harmonized,
)

console = Console()

# The 6 OpenRouter panel models (MedGemma 4B was self-hosted on an H100 -> excluded here).
PANEL = [
    "meta-llama/llama-4-maverick",
    "openai/gpt-oss-120b",
    "qwen/qwen-2.5-72b-instruct",
    "meta-llama/llama-3.3-70b-instruct",
    "microsoft/phi-4",
    "meta-llama/llama-3.1-8b-instruct",
]


def slug(model_id: str) -> str:
    return model_id.replace("/", "-")


def _one_case(client: OpenRouter, model_id: str, i: int, row, pheno: list,
              extra: dict | None = None) -> list[dict]:
    """Extract all phenotypes for a single case. Errors map every cell to 'error'
    (dropped by the scorer), matching the main pipeline. Returns the row dicts."""
    pmid = str(row.PMID)
    try:
        completion = client.complete(
            model=model_id,
            system=HARMONIZED_SYSTEM_PROMPT,
            user=build_user_prompt_harmonized(row.narrative_full),
            temperature=0.0,
            max_tokens=1024,
            extra=extra,
        )
        parsed = parse_response_harmonized(completion.text, pheno)
        return [{
            "case_idx": i, "pmid": pmid, "patient_uid": row.patient_uid,
            "model": model_id, "provider": "openrouter", "variant": "harmonized",
            "phenotype": pid, "present": val["present"], "evidence": val["evidence"],
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
            "cost_usd": completion.cost_usd, "latency_s": completion.latency_s,
        } for pid, val in parsed.items()]
    except Exception as e:  # noqa: BLE001 -- match main pipeline: record, continue
        console.print(f"[red]Error case {i} (pmid {pmid})[/]: {e}")
        return [{
            "case_idx": i, "pmid": pmid, "patient_uid": row.patient_uid,
            "model": model_id, "provider": "openrouter", "variant": "harmonized",
            "phenotype": p["id"], "present": "error", "evidence": str(e)[:200],
            "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "latency_s": 0.0,
        } for p in pheno]


def run_one(model_id: str, df: pd.DataFrame, pheno: list, out_path: Path,
            workers: int = 8, extra: dict | None = None) -> int:
    # httpx.Client is thread-safe for concurrent requests; one shared client per model.
    client = OpenRouter()
    rows: list[dict] = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_one_case, client, model_id, i, row, pheno, extra): i
                    for i, row in enumerate(df.itertuples(index=False))}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{model_id} [harmonized]"):
                rows.extend(fut.result())
    finally:
        client.close()

    rows.sort(key=lambda r: (r["case_idx"], r["phenotype"]))  # deterministic order
    n_error = sum(1 for r in rows if r["present"] == "error") // len(pheno)
    n_parse_neg = sum(1 for r in rows if r["present"] == "uncertain")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_path)
    console.print(f"[green]SUCCESS:[/] {model_id} -> {out_path} "
                  f"({len(rows)} rows; parse->neg cells={n_parse_neg}; api-error cases={n_error})")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=Path("data/cache/cases_curated_500.parquet"))
    ap.add_argument("--phenotypes", type=Path, default=Path("configs/phenotypes.yaml"))
    ap.add_argument("--outdir", type=Path, default=Path("data/results"))
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--all", action="store_true", help="run all 6 OpenRouter panel models")
    ap.add_argument("--limit", type=int, default=0, help="only first N cases (smoke test)")
    ap.add_argument("--workers", type=int, default=8, help="concurrent requests per model")
    ap.add_argument("--provider-order", type=str, default="",
                    help="comma-separated OpenRouter provider order to pin (no fallbacks), "
                         "e.g. 'DeepInfra' to route around a broken/rate-limited provider")
    args = ap.parse_args()

    extra = None
    if args.provider_order:
        extra = {"provider": {"order": [p.strip() for p in args.provider_order.split(",")],
                              "allow_fallbacks": False}}

    df = pd.read_parquet(args.cases)
    if args.limit:
        df = df.head(args.limit)
    pheno = yaml.safe_load(args.phenotypes.read_text(encoding="utf-8"))["phenotypes"]

    models = PANEL if args.all else [args.model]
    if not models or models == [""]:
        raise SystemExit("Specify --model <id> or --all")

    console.print(f"[cyan]Harmonized ablation: {len(models)} model(s), {len(df)} cases, temp 0[/]")
    for model_id in models:
        suffix = "_harmonized" if not args.limit else f"_harmonized_smoke{args.limit}"
        out_path = args.outdir / f"run_{slug(model_id)}{suffix}.parquet"
        try:
            run_one(model_id, df, pheno, out_path, workers=args.workers, extra=extra)
        except Exception as e:  # noqa: BLE001
            console.print(f"[red]FAILURE:[/] {model_id}: {e}")
            traceback.print_exc()

    console.print("[bold green]ALL_MODELS_DONE[/]")


if __name__ == "__main__":
    main()
