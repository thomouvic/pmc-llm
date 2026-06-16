#!/bin/bash
#SBATCH --account=def-thomo
#SBATCH --job-name=medgemma-4b-red
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/medgemma-red-%j.out
#SBATCH --error=logs/medgemma-red-%j.err
#
# Redacted-variant-only run. Submitted in parallel with the combined job to dodge
# the 120-min wall-time cap on the serial both-variants script. ~85 min wall time
# expected at ~11 sec/case on H100.

set -euo pipefail
cd /project/def-thomo/thomo/tomi-new

module load StdEnv/2023 python/3.11.5 scipy-stack/2025a arrow/24.0.0 cuda/12.6
source .venv/bin/activate

mkdir -p logs data/results

echo "Running on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python -m src.run_medgemma_local \
    --variant redacted \
    --out data/results/run_google-medgemma-4b-it_redacted.parquet

echo "Done. Result file:"
ls -la data/results/run_google-medgemma-4b-it_redacted.parquet
