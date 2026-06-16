#!/bin/bash
#SBATCH --account=def-thomo
#SBATCH --job-name=medgemma-4b
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/medgemma-%j.out
#SBATCH --error=logs/medgemma-%j.err
#
# Run MedGemma 4B inference on the curated 500-case PMC sample, both variants.
# Self-hosted on a Fir H100 MIG slice. ~8 GB model in bf16 fits 20 GB MIG with
# headroom for KV cache.

set -euo pipefail
cd /project/def-thomo/thomo/tomi-new

module load StdEnv/2023 python/3.11.5 scipy-stack/2025a arrow/24.0.0 cuda/12.6
source .venv/bin/activate

mkdir -p logs data/results

echo "Running on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Avoid HF hub network access from the compute node (no internet on Fir compute
# nodes). The weights were pre-downloaded on the login node to
# /project/def-thomo/thomo/models/medgemma-4b-it/.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Speed up tokenizer + avoid the parallelism-after-fork warning
export TOKENIZERS_PARALLELISM=false

echo "===> FULL variant"
python -m src.run_medgemma_local \
    --variant full \
    --out data/results/run_google-medgemma-4b-it_full.parquet

echo "===> REDACTED variant"
python -m src.run_medgemma_local \
    --variant redacted \
    --out data/results/run_google-medgemma-4b-it_redacted.parquet

echo "Done. Result files:"
ls -la data/results/run_google-medgemma-4b-it_*.parquet
