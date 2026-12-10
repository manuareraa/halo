#!/usr/bin/env bash
# Score a model on the Receipts report split, end to end, from the repo root inside the Halo image:
#   bash examples/grpo/environmental/receipts/run_eval.sh [--checkpoint trained|base|<hub id>] [--seeds "0 1 2"]
#                                                         [--num_samples 4] [--num_examples 0 (all)] [--out <dir>]
# 1. Downloads the data at a pinned revision (report split + corpus) into <out>/data; search is offline BM25.
# 2. Uses the vLLM server at $VLLM_SERVER_URL if one answers /health (its first served model, or $MODEL).
#    Otherwise serves the checkpoint itself on GPU $SERVE_GPU (default 0): with `vllm` from PATH, else from a
#    venv it builds once with vLLM 0.32.0 pinned to the halo:vllm-0.32.0 image's versions, and stops it on exit.
# 3. Runs eval_receipts.py once per seed (4 samples per item, the env's 8 turns) and prints task success and
#    the made-up citation rate per seed.
# Every step is logged to <out>/run_eval.log. Private Hub repos need HF_TOKEN in the environment.
set -euo pipefail

RECIPE="examples/grpo/environmental/receipts"
DATA_REPO="manuareraa/receipts-data"
DATA_REV="fcf0757842aff577a7f124265b82ba7964fabc04"
TRAINED="manuareraa/receipts-ministral3-8b"
TRAINED_REV="79169267dae5951bbd80c344762f36b878a3a612"
BASE="mistralai/Ministral-3-8B-Instruct-2512-BF16"
VLLM_VERSION="0.32.0"

checkpoint=trained; seeds="0"; num_samples=4; num_examples=0; out=""
while [ $# -gt 0 ]; do
  case "$1" in
    --checkpoint) checkpoint=$2; shift ;;
    --seeds|--seed) seeds=$2; shift ;;
    --num_samples) num_samples=$2; shift ;;
    --num_examples) num_examples=$2; shift ;;
    --out) out=$2; shift ;;
    -h|--help) sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
  shift
done
case "$checkpoint" in
  trained) model_id=$TRAINED; model_rev=$TRAINED_REV ;;
  base) model_id=$BASE; model_rev=main ;;
  *) model_id=$checkpoint; model_rev=main ;;
esac

[ -f "$RECIPE/eval_receipts.py" ] || { echo "run from the repo root ($RECIPE not found)" >&2; exit 2; }
out=${out:-data/receipts/eval-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out"
out=$(cd "$out" && pwd)
LOG="$out/run_eval.log"
exec > >(tee -a "$LOG") 2>&1
log() { echo "[run_eval] $(date -Is) $*"; }
log "start in $PWD: checkpoint $model_id@$model_rev, seeds '$seeds', $num_samples samples per item, out $out"

log "step 1/3: data $DATA_REPO@$DATA_REV -> $out/data"
python - "$DATA_REPO" "$DATA_REV" "$out/data" <<'EOF'
import sys
from huggingface_hub import snapshot_download

repo, rev, dest = sys.argv[1:]
path = snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=dest,
                         allow_patterns=["README.md", "eval/*", "corpus.filtered.jsonl"])
print("[run_eval] data at", path)
EOF
report="$out/data/eval/report-00000-of-00001.parquet"
for f in "$out/data/corpus.filtered.jsonl" "$report"; do [ -s "$f" ] || { log "$f missing after download"; exit 3; }; done

server_pid=""
stop_server() {
  if [ -n "$server_pid" ] && kill -0 "$server_pid" 2>/dev/null; then
    log "stopping the vLLM server (pid $server_pid)"
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap stop_server EXIT

url=${VLLM_SERVER_URL:-}
if [ -n "$url" ] && curl -sf "$url/health" >/dev/null; then
  log "step 2/3: using the running vLLM server at $url"
  served=${MODEL:-$(curl -sf "$url/v1/models" | python -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')}
else
  port=${PORT:-8000}
  url="http://localhost:$port"
  served="receipts"
  if command -v vllm >/dev/null; then
    vllm_bin=$(command -v vllm)
  else
    venv=${VLLM_VENV:-$PWD/data/receipts/vllm-$VLLM_VERSION-pinned-venv}
    vllm_bin="$venv/bin/vllm"
    if [ ! -x "$vllm_bin" ]; then
      log "step 2/3: no vllm on PATH; installing vLLM $VLLM_VERSION into $venv (one time, a few minutes)"
      # The halo:vllm-0.32.0 image's own versions (local builds dropped): newer mistral_common breaks tool calls.
      pins="$out/vllm-pins.txt"
      grep -v '+' "$RECIPE/launch/vllm-image-pins.txt" > "$pins"
      if command -v uv >/dev/null; then
        uv venv --python 3.12 "$venv"
        uv pip install --python "$venv/bin/python" -c "$pins" "vllm==$VLLM_VERSION"
      else
        python -m venv "$venv"
        "$venv/bin/pip" install -c "$pins" "vllm==$VLLM_VERSION"
      fi
    fi
  fi
  log "step 2/3: serving $model_id@$model_rev as '$served' on :$port (GPU ${SERVE_GPU:-0}) with $vllm_bin"
  # Every eval number in the writeup serves HF-format weights with the Mistral tokenizer, as below.
  VLLM_ENFORCE_STRICT_TOOL_CALLING=0 CUDA_VISIBLE_DEVICES=${SERVE_GPU:-0} "$vllm_bin" serve "$model_id" \
    --revision "$model_rev" --served-model-name "$served" --port "$port" \
    --gpu-memory-utilization 0.85 --dtype auto --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser mistral --config-format hf --load-format safetensors \
    --tokenizer-mode mistral --max-model-len 16384 --limit-mm-per-prompt '{"image": 0}' \
    > "$out/vllm.log" 2>&1 &
  server_pid=$!
  for _ in $(seq 1 360); do
    curl -sf "$url/health" >/dev/null && break
    kill -0 "$server_pid" 2>/dev/null || { log "the vLLM server exited; tail of $out/vllm.log:"; tail -n 40 "$out/vllm.log"; exit 4; }
    sleep 5
  done
  curl -sf "$url/health" >/dev/null || { log "the vLLM server is not healthy after 30 minutes"; tail -n 40 "$out/vllm.log"; exit 4; }
  log "vLLM server healthy"
fi

for seed in $seeds; do
  log "step 3/3: eval seed $seed -> $out/seed$seed/results.json"
  mkdir -p "$out/seed$seed"
  PYTHONPATH="$PWD:$PWD/$RECIPE" python "$RECIPE/eval_receipts.py" \
    --training_config "$RECIPE/ministral3-8b-receipts-lora.yaml" \
    --env_kwargs "{\"corpus_path\": \"$out/data/corpus.filtered.jsonl\"}" \
    --dataset "$report" --split report \
    --context_fields id gold_url gold_quote family --id_field id --group_by family \
    --num_examples "$num_examples" --num_samples "$num_samples" --max_workers 64 \
    --base_url "$url/v1" --model "$served" --seed "$seed" --output_path "$out/seed$seed/results.json" \
    --save_trajectories "$out/seed$seed/trajectories.jsonl"
done

log "task success (item mean of the per-sample success) per seed:"
PYTHONPATH="$PWD/$RECIPE" python - "$out" $seeds <<'EOF'
import json
import sys
from pathlib import Path

from compare_evals import MADE_UP, SOLVED, item_means

out, seeds = Path(sys.argv[1]), sys.argv[2:]
rates = []
for seed in seeds:
    items = item_means(json.loads((out / f"seed{seed}" / "results.json").read_text()))
    answered = [i["means"][MADE_UP] for i in items.values() if MADE_UP in i["means"]]
    if not answered:
        sys.exit(f"[run_eval] seed {seed}: no episode finished (generation errors?): read the eval output above "
                 "and <out>/vllm.log")
    made_up = f"{sum(answered) / len(answered):.3f}"
    scored = [i["means"][SOLVED] for i in items.values()]
    rates.append(sum(scored) / len(scored))
    print(f"[run_eval] seed {seed}: task success {rates[-1]:.3f} over {len(items)} items; "
          f"made-up citations {made_up} of answered")
print(f"[run_eval] mean task success over {len(rates)} seed(s): {sum(rates) / len(rates):.3f}")
EOF
log "done; log at $LOG"
