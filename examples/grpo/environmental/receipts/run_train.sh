#!/usr/bin/env bash
# Train the Receipts LoRA from a clean checkout: fetch the public data from the Hub into data/receipts/, then launch
# the trainer (GPU 0). The rollout server must already serve the base model on :8000 (GPU 1), from the
# halo:vllm-0.32.0 image, with the weight-sync flags of launch/modal_train.py (VLLM_CMD):
#   vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --port 8000 --gpu-memory-utilization 0.85 --dtype auto \
#     --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids \
#     --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser mistral \
#     --config-format mistral --tokenizer-mode mistral --load-format mistral --max-model-len 16384
# Run from the repo root mounted at /workspace (the config's corpus_path is absolute for the Ray actors):
#   bash examples/grpo/environmental/receipts/run_train.sh [--max_steps=40] [extra --key=value overrides]
# Every step is logged to data/receipts/run_train-<time>.log.
set -euo pipefail

DATA_REPO="manuareraa/receipts-data"
RECIPE="examples/grpo/environmental/receipts"
mkdir -p data/receipts
LOG="data/receipts/run_train-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "[run_train] $(date -Is) start in $PWD, log $LOG"

if [ "$(pwd -P)" != "/workspace" ]; then
  echo "[run_train] the config reads /workspace/data/receipts/corpus.filtered.jsonl; run from /workspace" >&2
  exit 2
fi

echo "[run_train] fetching $DATA_REPO (train config -> data/receipts/dataset, corpus.filtered.jsonl)"
python - "$DATA_REPO" <<'EOF'
import sys
from datasets import load_dataset
from huggingface_hub import hf_hub_download

repo = sys.argv[1]
tree = load_dataset(repo, "train")
tree.save_to_disk("data/receipts/dataset")
print("[run_train] dataset:", {k: len(v) for k, v in tree.items()})
path = hf_hub_download(repo, "corpus.filtered.jsonl", repo_type="dataset", local_dir="data/receipts")
print("[run_train] corpus:", path)
EOF

echo "[run_train] checking the rollout server on :8000"
curl -sf http://localhost:8000/health >/dev/null || { echo "[run_train] no rollout server on :8000 (see header)" >&2; exit 3; }

echo "[run_train] training"
PYTHONPATH="$PWD:$PWD/$RECIPE" CUDA_VISIBLE_DEVICES="${TRAIN_GPU:-0}" torchrun --nproc_per_node=1 \
  "$RECIPE/train_receipts.py" "$RECIPE/ministral3-8b-receipts-lora.yaml" --max_steps=40 --save_strategy=steps --save_steps=20 --eval_steps=20 \
  --rollout_server_url=http://localhost:8000 --report_to=none "$@"
echo "[run_train] $(date -Is) done"
