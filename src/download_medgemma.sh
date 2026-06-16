#!/bin/bash
# Download MedGemma 4B IT weights on the Fir login node into /project/def-thomo/thomo/models/.
# Reads HF_TOKEN from the repo-root .env (rsync'd from laptop). ~8 GB, 5-10 min.
set -euo pipefail

ENV_FILE=/project/def-thomo/thomo/tomi-new/.env
MODEL_DIR=/project/def-thomo/thomo/models/medgemma-4b-it

module load StdEnv/2023 python/3.11.5 scipy-stack/2025a arrow/24.0.0 cuda/12.6
source /project/def-thomo/thomo/tomi-new/.venv/bin/activate

# Extract HF_TOKEN robustly (handles potential CRLF + trailing whitespace)
HF_TOKEN_VAL=$(grep -E '^HF_TOKEN=' "$ENV_FILE" | head -1 | cut -d= -f2- | tr -d '\r\n[:space:]')
if [ -z "$HF_TOKEN_VAL" ]; then
  echo "ERROR: HF_TOKEN not found in $ENV_FILE" >&2
  exit 1
fi
echo "HF_TOKEN: ${HF_TOKEN_VAL:0:6}…${HF_TOKEN_VAL: -4} (len=${#HF_TOKEN_VAL})"
export HF_TOKEN="$HF_TOKEN_VAL"

mkdir -p "$MODEL_DIR"

python - << 'PYEOF'
import os, sys
from huggingface_hub import snapshot_download
token = os.environ["HF_TOKEN"]
p = snapshot_download(
    repo_id="google/medgemma-4b-it",
    local_dir="/project/def-thomo/thomo/models/medgemma-4b-it",
    token=token,
)
print("DOWNLOAD_DONE", p)
PYEOF
