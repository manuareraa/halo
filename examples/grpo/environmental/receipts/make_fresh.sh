#!/usr/bin/env bash
# Write new Receipts questions with your own model and key, then score a checkpoint on them, from the repo root
# inside the Halo image:
#   API_KEY=... bash examples/grpo/environmental/receipts/make_fresh.sh --base-url <OpenAI-compatible /v1 url>
#        --model <model id> [--api-key-env API_KEY] [--max-total-tokens 2000000] [--max-tokens 8000]
#        [--reasoning-effort low] [--max-pages 0 (all 100)] [--pages <jsonl>] [--out <dir>] [--eval-only]
#        [-- <run_eval.sh options, e.g. --checkpoint base --seeds "0 1 2">]
# 1. Downloads the pinned corpus and the 100 fresh pages (4 topic families no checkpoint trained or was selected on);
#    --pages uses your own crawl instead (corpus.py rows: page_id, url, title, family, split, text).
# 2. questions.py drafts questions from those pages with your model and judges each one for answerability.
# 3. build_fresh.py rechecks every item and refuses any whose gold page is in the training corpus.
# 4. run_eval.sh scores the checkpoint on the new items against the corpus plus the fresh pages.
# Every step is logged to <out>/make_fresh.log; replies are cached in <out>/cache, so a rerun costs nothing.
set -euo pipefail

RECIPE="examples/grpo/environmental/receipts"
DATA_REPO="manuareraa/receipts-data"
DATA_REV="be366b5f18785da778c44d20ff0ad363236f1a0c"

base_url=""; model=""; key_env=API_KEY; max_total=2000000; max_tokens=8000; effort=""; max_pages=0; pages=""
out=""; eval_only=0; eval_args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --base-url) base_url=$2; shift ;;
    --model) model=$2; shift ;;
    --api-key-env) key_env=$2; shift ;;
    --max-total-tokens) max_total=$2; shift ;;
    --max-tokens) max_tokens=$2; shift ;;
    --reasoning-effort) effort=$2; shift ;;
    --max-pages) max_pages=$2; shift ;;
    --pages) pages=$2; shift ;;
    --out) out=$2; shift ;;
    --eval-only) eval_only=1 ;;
    --) shift; eval_args=("$@"); break ;;
    -h|--help) sed -n '2,13s/^# \{0,1\}//p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
  shift
done
[ -f "$RECIPE/questions.py" ] || { echo "run from the repo root ($RECIPE not found)" >&2; exit 2; }
[ -n "$base_url" ] && [ -n "$model" ] || { echo "--base-url and --model are required (try --help)" >&2; exit 2; }
[ -n "${!key_env:-}" ] || { echo "$key_env is not set: export your key under that name or pass --api-key-env" >&2; exit 2; }
[ -z "$pages" ] || [ -s "$pages" ] || { echo "--pages $pages is missing or empty" >&2; exit 2; }
[ -z "$pages" ] || pages="$(cd "$(dirname "$pages")" && pwd)/$(basename "$pages")"

out=${out:-data/receipts/fresh-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out"
out=$(cd "$out" && pwd)
LOG="$out/make_fresh.log"
exec > >(tee -a "$LOG") 2>&1
log() { echo "[make_fresh] $(date -Is) $*"; }
log "start in $PWD: model $model at $base_url (key from \$$key_env), out $out"

log "step 1/4: corpus $DATA_REPO@$DATA_REV -> $out/data"
python - "$DATA_REPO" "$DATA_REV" "$out/data" <<'EOF'
import sys
from huggingface_hub import snapshot_download

repo, rev, dest = sys.argv[1:]
snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=dest,
                  allow_patterns=["README.md", "corpus.filtered.jsonl", "corpus.fresh-pages.jsonl"])
EOF
pages=${pages:-$out/data/corpus.fresh-pages.jsonl}
for f in "$out/data/corpus.filtered.jsonl" "$pages"; do [ -s "$f" ] || { log "$f missing"; exit 3; }; done
log "pages $pages ($(grep -c . "$pages") pages)"

items="$out/items.jsonl"
if [ "$eval_only" = 1 ] && [ -s "$out/eval_dataset/dataset_dict.json" ]; then
  log "steps 2-3 skipped (--eval-only): using $out/eval_dataset"
else
  log "step 2/4: questions.py drafts and judges questions (replies cached in $out/cache)"
  question_args=(--corpus "$pages" --out "$items" --split all --base-url "$base_url" --model "$model"
                 --api-key-env "$key_env" --max-total-tokens "$max_total" --max-tokens "$max_tokens"
                 --max-pages "$max_pages" --cache-dir "$out/cache")
  [ -z "$effort" ] || question_args+=(--reasoning-effort "$effort")
  PYTHONPATH="$PWD:$PWD/$RECIPE" python "$RECIPE/questions.py" "${question_args[@]}"
  [ -s "$items" ] || { log "questions.py wrote no items: read the log above"; exit 4; }
  log "$(grep -c . "$items") items written to $items"

  log "step 3/4: build_fresh.py rechecks the items and merges the corpus -> $out/eval_dataset"
  PYTHONPATH="$PWD:$PWD/$RECIPE" python "$RECIPE/build_fresh.py" --items "$items" --fresh-corpus "$pages" \
    --corpus "$out/data/corpus.filtered.jsonl" --out "$out"
fi
for f in "$out/eval_dataset" "$out/corpus.merged.jsonl"; do [ -e "$f" ] || { log "$f missing after build"; exit 4; }; done

log "step 4/4: run_eval.sh ${eval_args[*]:-} on the new items"
bash "$RECIPE/run_eval.sh" --dataset "$out/eval_dataset" --corpus "$out/corpus.merged.jsonl" --split fresh \
  --out "$out/eval" "${eval_args[@]}"
log "done; log at $LOG, scores in $out/eval/run_eval.log"
