#!/usr/bin/env bash
# Train the Receipts LoRA from a clean checkout: fetch the public data from the Hub into data/receipts/, then launch
# the trainer (GPU 0). The rollout server must already serve the base model on :8000 (GPU 1), from the
# halo:vllm-0.32.0 image, with the weight-sync flags of launch/modal_train.py (VLLM_CMD):
#   vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --port 8000 --gpu-memory-utilization 0.85 --dtype auto \
#     --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids \
#     --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser mistral \
#     --config-format mistral --tokenizer-mode mistral --load-format mistral --max-model-len 16384
# Run from the repo root mounted at /workspace (the config's corpus_path is absolute for the Ray actors):
#   bash examples/grpo/environmental/receipts/run_train.sh [extra --key=value overrides]
# The shipped full-40 adapter is step 40 of a 60-step cosine schedule, so by default this trains with
# MAX_STEPS=60 and stops once the step-40 checkpoint is saved (STOP_AT_STEP=40; 0 runs all MAX_STEPS).
# Set MAX_STEPS / STOP_AT_STEP / OUTPUT_DIR as env vars, not flags: the trainer's parser rejects a key given twice.
# Checkpoints go to OUTPUT_DIR (default checkpoints/receipts-ministral3-8b-lora); the adapter is checkpoint-40.
# Every step is logged to data/receipts/run_train-<time>.log.
set -euo pipefail

DATA_REPO="manuareraa/receipts-data"
RECIPE="examples/grpo/environmental/receipts"
MAX_STEPS="${MAX_STEPS:-60}"
STOP_AT_STEP="${STOP_AT_STEP:-40}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/receipts-ministral3-8b-lora}"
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

case "$STOP_AT_STEP" in ''|*[!0-9]*) echo "[run_train] STOP_AT_STEP must be a whole number" >&2; exit 4;; esac
if [ "$STOP_AT_STEP" -gt 0 ] && { [ $((STOP_AT_STEP % 20)) -ne 0 ] || [ "$STOP_AT_STEP" -ge "$MAX_STEPS" ]; }; then
  echo "[run_train] STOP_AT_STEP=$STOP_AT_STEP must be a multiple of save_steps (20) below MAX_STEPS=$MAX_STEPS, or 0" >&2; exit 4
fi
if [ "$STOP_AT_STEP" -gt 0 ] && [ -e "$OUTPUT_DIR/checkpoint-$STOP_AT_STEP" ]; then
  echo "[run_train] $OUTPUT_DIR/checkpoint-$STOP_AT_STEP already exists; move it or set OUTPUT_DIR" >&2; exit 4
fi

echo "[run_train] training: max_steps=$MAX_STEPS stop_at_step=$STOP_AT_STEP output_dir=$OUTPUT_DIR"
PYTHONPATH="$PWD:$PWD/$RECIPE" CUDA_VISIBLE_DEVICES="${TRAIN_GPU:-0}" torchrun --nproc_per_node=1 \
  "$RECIPE/train_receipts.py" "$RECIPE/ministral3-8b-receipts-lora.yaml" --max_steps="$MAX_STEPS" \
  --output_dir="$OUTPUT_DIR" --save_strategy=steps --save_steps=20 --eval_steps=20 \
  --rollout_server_url=http://localhost:8000 --report_to=none "$@" &
trainer=$!
stop_trainer() { kill -TERM "$trainer" 2>/dev/null || true; }
trap stop_trainer EXIT
trap 'echo "[run_train] interrupted; stopping the trainer" >&2; exit 130' INT TERM
done_marker="$OUTPUT_DIR/checkpoint-$STOP_AT_STEP/trainer_state.json"
while kill -0 "$trainer" 2>/dev/null; do
  if [ "$STOP_AT_STEP" -gt 0 ] && [ -f "$done_marker" ]; then
    sleep 30  # trainer_state.json is written last; let the save settle
    echo "[run_train] step-$STOP_AT_STEP checkpoint complete ($done_marker); stopping the trainer"
    kill -TERM "$trainer" 2>/dev/null || true
    wait "$trainer" || true
    echo "[run_train] $(date -Is) done: adapter at $OUTPUT_DIR/checkpoint-$STOP_AT_STEP"
    exit 0
  fi
  sleep 10
done
rc=0; wait "$trainer" || rc=$?
echo "[run_train] $(date -Is) trainer exited rc=$rc"
exit "$rc"
