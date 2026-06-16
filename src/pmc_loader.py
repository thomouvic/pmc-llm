"""Load PMC-Patients V2 from HuggingFace and produce a fixed-size sample.

Usage:
  python -m src.pmc_loader  --n 10000  --seed 42  --out data/cache/sample.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from rich.console import Console

console = Console()

PMC_DATASET = "zhengyun21/PMC-Patients"
PMC_FILENAME = "PMC-Patients-V2.json"


def sample(n: int, seed: int, out_path: Path) -> pd.DataFrame:
    console.print(f"[cyan]Loading[/] {PMC_DATASET} from HuggingFace ...")
    # datasets/pyarrow fails on PMC-Patients-V2 due to a mixed-type `age` column.
    # Load the JSON file directly with pandas, which tolerates mixed types.
    local_path = hf_hub_download(repo_id=PMC_DATASET, filename=PMC_FILENAME, repo_type="dataset")
    console.print(f"  Reading {local_path}")
    df = pd.read_json(local_path)
    console.print(f"  Total cases available: {len(df):,}")
    df_sample = df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)
    # `age`, `relevant_articles`, `similar_patients` are nested (list/dict). pyarrow can stumble on
    # mixed-type leaves; serialize nested columns to JSON strings so parquet can store them losslessly.
    import json
    for col in df_sample.columns:
        if df_sample[col].apply(lambda x: isinstance(x, (list, dict))).any():
            df_sample[col] = df_sample[col].apply(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_sample.to_parquet(out_path)
    console.print(f"[green]Wrote[/] {out_path}  ({len(df_sample):,} cases)")
    return df_sample


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/cache/sample.parquet"))
    args = ap.parse_args()
    sample(args.n, args.seed, args.out)


if __name__ == "__main__":
    main()
