"""Emit the trace of dropped cells for the main evaluation (R1.8).

Scans the full-variant subject runs for cells where the model returned no usable
label (present == 'error': an API/transport error that persisted after retries,
not a parseable answer). These cells are dropped from scoring, mapped to NaN and
excluded from that model's agreed cells, so a model is scored only on the cells it
actually answered (never silently counted as negative).

Input : data/results/run_*_full.parquet (one per subject model)
Output: data/results/parse_failures.csv
"""
from pathlib import Path
import glob
import pandas as pd

OUT = Path("data/results/parse_failures.csv")
BAD = {"error", "", "nan", "<NA>", "None"}
STATUS = "API error (empty completion after retries)"
DECISION = "dropped (mapped to NaN, excluded from that model's agreed cells)"


def main() -> None:
    rows = []
    for f in sorted(glob.glob("data/results/run_*_full.parquet")):
        d = pd.read_parquet(f)
        col = "present" if "present" in d.columns else "label"
        bad = d[d[col].astype(str).isin(BAD)]
        for _, r in bad.iterrows():
            rows.append({
                "model": r.get("model", ""),
                "patient_uid": r.get("patient_uid", ""),
                "pmid": r.get("pmid", ""),
                "phenotype": r["phenotype"],
                "variant": r.get("variant", "full"),
                "status": STATUS,
                "raw_output": "",
                "scoring_decision": DECISION,
            })
    out = (pd.DataFrame(rows)
           .sort_values(["model", "patient_uid", "phenotype"])
           .reset_index(drop=True))
    out.to_csv(OUT, index=False)
    print(f"[parse_failures] {len(out)} dropped cells across "
          f"{out['model'].nunique()} models -> {OUT}")
    print(out.groupby("model").size().to_dict())


if __name__ == "__main__":
    main()
