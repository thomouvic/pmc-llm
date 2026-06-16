#!/usr/bin/env bash
# Re-run the six OpenRouter panel models at pinned precision, full + redacted.
# Writes *_pinned.parquet alongside the originals (does not overwrite them until
# you've validated the numbers barely moved). MedGemma is self-hosted and excluded.
#
# Run from the repo root:  bash src/run_pinned_all.sh
set -euo pipefail

MODELS=(
  "meta-llama/llama-4-maverick"
  "openai/gpt-oss-120b"
  "qwen/qwen-2.5-72b-instruct"
  "meta-llama/llama-3.3-70b-instruct"
  "microsoft/phi-4"
  "meta-llama/llama-3.1-8b-instruct"
)

for m in "${MODELS[@]}"; do
  slug="${m//\//-}"
  for v in full redacted; do
    echo ">>> $m [$v]"
    python -m src.run_extraction_pinned --model "$m" --variant "$v" \
      --out "data/results/run_${slug}_${v}_pinned.parquet"
  done
done
echo "Done. Compare run_*_pinned.parquet against the originals before swapping in."
